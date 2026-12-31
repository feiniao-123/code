"""Single-launch, fixed-weight write/read ablations on the frozen development dialogue."""
import csv
import json
from pathlib import Path
from time import monotonic

import torch

from memoryr2_v1.memory import write_memory_json
from memoryr2_v1.v5_compress import compress
from memoryr2_v1.v5_retrieve import follow_up  # verify the optional read path at launch


def _json(path):
    return json.loads(path.read_bytes())


def _csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _questions(folder):
    rows = [json.loads(s) for s in (folder/"learned.jsonl").read_bytes().splitlines()]
    keyed = {(r["sample_id"],r["qa_sign"]):r for r in rows}
    if not rows or len(rows) != len(keyed):
        raise ValueError("Empty or duplicate V5 predictions")
    return keyed


def compare(out, times, *, bd=False, v6=False):
    readers = ("v6_time","v6_focus","v6_read") if v6 else () if bd else ("v5_c",)
    for reader in readers:
        for name in ("learned_memory.json", "decisions.jsonl", "swaps.json"):
            if (out/"baseline"/name).read_bytes() != (out/reader/name).read_bytes():
                raise ValueError(f"Read-only comparison changed {name}")
    base = _questions(out/"baseline")
    summary, details = [], []
    arms = ("baseline", "v5_b", "v5_d") if bd else ("baseline", "v5_a", "v5_c")
    if v6:
        arms = ("baseline", *readers, "v6_fact")
    for arm in arms:
        folder = out/arm
        rows = _questions(folder)
        if rows.keys() != base.keys():
            raise ValueError("Different question sets")
        metrics = _json(folder/"learned_metrics.json")
        swaps = _json(folder/"swaps.json")
        if (bd or v6) and (metrics["qa_reranker_candidate_method"] != "hybrid" or
                   any("residual_read" in r for r in rows.values())):
            raise ValueError("Expected the original Hybrid retrieval")
        changes = []
        changed = gained = lost = 0
        probes = []
        for key, row in rows.items():
            initial = base[key]
            if any(row[k] != initial[k] for k in ("question","reference","category","expected_evidence")):
                raise ValueError("Mismatched development questions")
            read = row.get("residual_read", {})
            if v6:
                assist = row.get("read_assist", {})
                if arm in readers:
                    if assist.get("mode") != arm[3:] or any(row[k]!=initial[k] for k in (
                            "reranker_candidate_ids","reranker_selected_ids","candidate_memory_ids",
                            "retrieved_memory_ids","budget_skipped_memory_ids","context_evidence_ids")):
                        raise ValueError("Read assistance changed retrieval, packing or order")
                elif assist:
                    raise ValueError("Unexpected read intervention")
            if arm == "v5_c":
                if (not read or read["first_pool"] != initial["reranker_candidate_ids"] or
                        row["reranker_selected_ids"] != initial["reranker_selected_ids"] or
                        read["first_top_ids"] != initial["candidate_memory_ids"][:row["qa_top_k"]]):
                    raise RuntimeError("First-pass retrieval differs from the shared baseline")
                probes.append(read)
            original = initial["retrieved_memory_ids"]
            current = row["retrieved_memory_ids"]
            if len(set(current)) != len(current) or len(current) > row["qa_top_k"]:
                raise ValueError("Invalid answer context")
            changed += int(original != current)
            scored = row["category"] != 5 and bool(str(row["reference"] or "").strip())
            if scored:
                delta = row["answer_f1"]-initial["answer_f1"]
                changes.append(delta)
                gained += int(row["context_evidence_recall"] > initial["context_evidence_recall"])
                lost += int(row["context_evidence_recall"] < initial["context_evidence_recall"])
            if arm != "baseline":
                details.append(dict(arm=arm, sample=key[0], qa_sign=key[1], category=row["category"],
                    question=row["question"], reference=row["reference"], baseline=initial["prediction"],
                    prediction=row["prediction"], baseline_f1=initial["answer_f1"] if scored else "",
                    f1=row["answer_f1"] if scored else "", delta=delta if scored else "",
                    base_context=initial["context_evidence_recall"], context=row["context_evidence_recall"],
                    gained=" ".join(sorted(set(current)-set(original))),
                    lost=" ".join(sorted(set(original)-set(current))), query=read.get("query",""),
                    promoted=" ".join(read.get("promoted",[]))))
                if v6:
                    details[-1].update(assisted=assist.get("applied",False),
                        focus=" ".join(assist.get("selected",[])),
                        dates=json.dumps(assist.get("hints",[])), citation_f1=row["citation_f1"],
                        base_citation_f1=initial["citation_f1"], cross=row["cross_session_recall"] is not None,
                        context_changed=current!=original)
        if not changes or len(changes) != metrics["answer_scored_questions"]:
            raise ValueError("Answer scoring denominator mismatch")
        summary.append(dict(arm=arm, questions=len(rows), scored=len(changes),
            answer_f1=100*metrics["answer_f1"], delta_points=100*sum(changes)/len(changes),
            citation_f1=100*metrics["citation_f1"], wins=sum(d>0 for d in changes),
            losses=sum(d<0 for d in changes), context_gain=gained, context_loss=lost,
            sources_stored=metrics["coverage"]["all_sources"],
            sources_in_pool=sum(set(r["expected_evidence"]) <= set(r["reranker_candidate_evidence_ids"])
                                for r in rows.values() if r["category"]!=5 and r["expected_evidence"]
                                and str(r.get("reference") or "").strip()),
            sources_in_context=sum(r["context_evidence_recall"]==1 for r in rows.values()
                                   if r["category"]!=5 and str(r.get("reference") or "").strip()),
            cross_stored=metrics["cross_session_all_stored_ids"],
            cross_pool=metrics["cross_session_all_reranker_candidate_evidence_ids"],
            cross_context=metrics["cross_session_questions_with_all_evidence"],
            detail_recall=metrics["stored_detail_recall"], restored=swaps["core_missing_restored"],
            quotes=swaps["retained"], tokens=swaps["tokens"], changed_contexts=changed,
            extra_searches=sum(p["searched"] for p in probes),
            extra_reranks=sum(bool(p["pool"]) for p in probes),
            invalid_extra=sum(p["valid"] is False for p in probes),
            promoted_questions=sum(bool(p["promoted"]) for p in probes),
            avg_visible_candidates=sum(len(r["reranker_candidate_ids"]) for r in rows.values())/len(rows),
            **times[arm]))
    _csv(out/"comparison.csv",summary)
    _csv(out/"per_question.csv",details)
    checks = (dict(same_core=True, same_candidates=True, reader="hybrid") if bd or v6 else
              dict(compression=_json(out/"v5_a/compression.json"),
                   identical_baseline_c_writes=True, identical_first_pass=True))
    if v6:
        checks.update(identical_read_writes=True, identical_ordered_read_contexts=True)
    write_memory_json(out,"comparison",dict(rows=summary, optimizer_steps=0, **checks))
    return summary


@torch.no_grad()
def run_study(exp, train, val, gather, lines):
    out, acc = exp.out, exp.acc
    exp.gather = gather
    exp.game_mode = "v4"
    exp.reader.qa_candidate_method = "hybrid"
    exp.prepare(train+[val])
    exp.restore(Path(exp.config["selector_init"]), resume=False)
    exp.policy.model.eval()
    frames = exp.cache[val["sample_id"]]["frames"]
    exp.log("[val] V5 fixed weights | core and original rule controls")
    exp.evaluate(0,val,mode="core",folder=out/"controls")
    acc.wait_for_everyone()
    exp.evaluate(0,val)
    acc.wait_for_everyone()
    times = {}
    for arm in ("baseline","v5_a","v5_c"):
        exp.log(f"[val] {arm} | {val['sample_id']} | frozen selectors")
        folder = out/arm
        start = monotonic()
        if arm == "baseline":
            original = exp.play_duo(frames)
            game = original
        elif arm == "v5_a":
            compact, trace = compress(frames, exp.count, exp.score_jobs)
            game = exp.play_duo(compact)
            if acc.is_main_process:
                for r in trace:
                    r["survived"] = r["dia_id"] in game.final
                lines(folder/"compression.jsonl",trace)
                stats = dict(candidates=len(trace), shortened=sum(r["saved"]>0 for r in trace),
                        before=sum(r["original_tokens"] for r in trace),
                        after=sum(r["tokens"] for r in trace),
                        shortened_retained=sum(r["survived"] and r["saved"]>0 for r in trace),
                        saved_on_retained=sum(r["saved"] for r in trace if r["survived"]),
                        added_ids=sorted(set(game.final)-set(original.final)),
                        lost_ids=sorted(set(original.final)-set(game.final)))
                write_memory_json(folder,"compression",stats)
                exp.log(f"[val] V5-A compressed {stats['shortened']}/{len(trace)} | "
                        f"retained savings={stats['saved_on_retained']} tokens")
        else:
            game = original  # shared write trajectory, no second pass over the writer
        acc.wait_for_everyone()
        read_start = monotonic()
        exp.evaluate(0,val,folder=folder,warm_start=True,prepared_game=game,residual_read=arm=="v5_c")
        acc.wait_for_everyone()
        times[arm] = dict(write_seconds=read_start-start if arm!="v5_c" else 0.,
                          read_seconds=monotonic()-read_start)
    if acc.is_main_process:
        for row in compare(out, times):
            exp.log(f"[val] {row['arm']} F1={row['answer_f1']:.2f} delta={row['delta_points']:+.2f} "
                    f"cross={row['cross_context']} W/L={row['wins']}/{row['losses']} "
                    f"extra reranks={row['extra_reranks']}")
    acc.wait_for_everyone()
