"""Freeze the two memory reads before computing training or evaluation returns."""
from pathlib import Path
import torch

from memoryr2_v1.data import load_locomo,get_split_samples
from memoryr2_v1.memory import write_memory_json
from memoryr2_v1.retention import _read_bank
from memoryr2_v1.v6_read import ReadAssist, ReadCache
from memoryr2_v1.v7_read import state, scorable
from prepare_locomo import SPLIT_IDS


def make_pair(a,b,records):
    for key in ("sample_id","qa_sign","question","category","reference","expected_evidence",
                "retrieved_memory_ids","context_evidence_ids","reranker_candidate_ids",
                "reranker_selected_ids","candidate_memory_ids","budget_skipped_memory_ids"):
        if a[key]!=b[key]:
            raise ValueError("Mismatch between two reads: "+key)
    context=[records[k] for k in a["retrieved_memory_ids"]]
    obs=state(a["question"],a["prediction"],context,a["citations"])
    return dict(state=obs,keep=a,refine=b)


@torch.no_grad()
def replay(exp,conv,gather,lines):
    name=conv["sample_id"]
    dest=exp.out/"memory"/name
    acc=exp.acc
    data=exp.cache[name]
    frames=data["frames"]
    game=exp.play_duo(frames)
    core=exp.bank(data["banks"][str(len(frames))])
    view=_read_bank(core,game.records(game.final))
    questions=[q for q in conv["questions"] if q.get("has_complete_evidence") or
               q["category"]==5 or str(q.get("answer") or "").strip()]
    if acc.is_main_process:
        write_memory_json(dest,"memory",view.export_state())
        write_memory_json(dest,"swaps",game.summary())
        lines(dest/"decisions.jsonl",[dict(dia_id=k,survived=k in game.final,**v)
                                     for k,v in game.events.items()])
    cache=ReadCache()
    selections={}
    local=questions[acc.process_index::acc.num_processes]
    def read(mode):
        return exp.reader._answer_questions(local,view,"terminal_memory",variant="reranked",
            read_cache=cache,read_assist=ReadAssist(mode,selections) if mode else None)
    first=read(None)
    # Match V6 batching and cache semantics, including the two component ablations.
    read("time")
    read("focus")
    second=read("read")
    pairs=[]
    for a,b in zip(first,second,strict=True):
        pair=make_pair(a,b,view.records)
        # The ordered Top K is retained, omit only the full-bank ranking tail from logs.
        for row in (a,b):
            row.pop("candidate_memory_ids")
        pairs.append(pair)
    pairs=sorted(gather(acc,pairs),key=lambda p:p["keep"]["qa_sign"])
    if len(pairs)!=len(questions) or len({p["keep"]["qa_sign"] for p in pairs})!=len(questions):
        raise ValueError("Missing or duplicate QA shards")
    if acc.is_main_process:
        lines(dest/"pairs.jsonl",pairs)
    exp.log(f"[core] {name} retained={len(game.final)} questions={len(pairs)} "
            f"scored={sum(map(scorable,pairs))}")
    return pairs


def collect(exp,gather,lines):
    conversations=load_locomo(exp.config["data_dir"])
    def split(name):
        rows=sorted(get_split_samples(conversations,name),key=lambda c:c["sample_id"])
        if tuple(c["sample_id"] for c in rows)!=tuple(sorted(SPLIT_IDS[name])):
            raise ValueError("Unexpected split: "+name)
        return rows
    train,dev=split("train"),split("val")
    exp.gather=gather
    exp.game_mode="v4"
    exp.reader.qa_candidate_method="hybrid"
    exp.prepare(train+dev)
    exp.restore(Path(exp.config["selector_init"]),resume=False)
    exp.policy.model.eval()
    train_pairs=[pair for conv in train for pair in replay(exp,conv,gather,lines) if scorable(pair)]
    valid=replay(exp,dev[0],gather,lines)
    if not train_pairs or not valid or any(p["keep"]["sample_id"] not in SPLIT_IDS["train"] for p in train_pairs):
        raise ValueError("Bad training partition")
    return train_pairs, valid
