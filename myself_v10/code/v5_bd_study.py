"""Frozen V4, V5-B and V5-D. All writing precedes the common diagnostic probes."""
from copy import deepcopy
from pathlib import Path
from statistics import fmean
from time import monotonic

import torch

from memoryr2_v1.duo import SwapGame
from memoryr2_v1.memory import write_memory_json
from memoryr2_v1.v5_bd import (Diversity, LIMIT, Reconstruction, distributed, likelihood,
                               masks, _support, _split)
from v5_study import compare


def diversity_metrics(encoder, game):
    ids = game.final
    if len(ids)<2:
        return dict(mean_nearest_cos=None, near_duplicate_quotes=0)
    vectors = torch.stack([encoder.cached(_split(game.quotes[k].text)[1]) for k in ids])
    sims = torch.nn.functional.normalize(vectors.float(), dim=1)
    nearest = (sims @ sims.T).fill_diagonal_(-1).max(dim=1).values
    return dict(mean_nearest_cos=float(nearest.mean()),near_duplicate_quotes=int((nearest>=.85).sum()))


def common_probes(frames):
    # Discard explicitly withdrawn sources. Only probe a SECOND position:
    # offer-time selection uses the primary position, never this one.
    available = {}
    for f in frames:
        for k in f["removed"]:
            available.pop(k,None)
        for row in f["candidates"]:
            options = masks(row["text"])
            if len(options)>1:
                available[row["dia_id"]] = options[1]
    return sorted(available.items())


def diagnose(exp, games, frames, gather, lines):
    acc = exp.acc
    tasks = common_probes(frames)
    facts = list(frames[-1]["active_claims"])
    texts = {name:[game.quotes[u].text for u in game.final] for name,game in games.items()}
    local = []
    for k,probe in tasks[acc.process_index::acc.num_processes]:
        support = _support(probe["masked"],facts)
        core_score = likelihood(exp.policy,probe,support)
        result = dict(dia_id=k, **probe, core_logp=core_score)
        for name,game in games.items():
            # Same number of retrieval slots per bank. Never force in the original.
            extra = _support(probe["masked"],texts[name],limit=3)
            score = likelihood(exp.policy,probe,support+extra) if extra else core_score
            result[name] = dict(logp=score, gain=score-core_score, stored=k in game.final,
                                exact_text_visible=game.quotes[k].text in extra)
        local.append(result)
    rows = sorted(gather(acc,local),key=lambda r:r["dia_id"])
    if [r["dia_id"] for r in rows] != [k for k,_ in tasks]:
        raise ValueError("Incomplete reconstruction diagnostics")
    if acc.is_main_process:
        lines(exp.out/"reconstruction.jsonl",rows)
    return rows


def audit_arm(game, original):
    if game.quotes != original.quotes or game.frames != original.frames:
        raise ValueError("Changed the shared candidates or core trajectory")
    if len(game.trace)!=len(game.frames):
        raise ValueError("Incomplete trace")
    for ids,frame in zip(game.trace,game.frames):
        if game.size(ids)>frame["cap"] or len(ids)!=len(set(ids)):
            raise ValueError("Invalid memory budget or repeated source")
    proposals = [e for e in game.events.values() if e.get("competitors")]
    return dict(offers=len(proposals), changed_decisions=sum(e.get("decision_changed",False) for e in proposals),
                matched_probes=sum(bool(e.get("memory_test",{}).get("matched")) for e in proposals),
                added_ids=sorted(set(game.final)-set(original.final)),
                lost_ids=sorted(set(original.final)-set(game.final)))


@torch.no_grad()
def run_bd(exp, train, val, gather, lines):
    acc, out = exp.acc, exp.out
    exp.gather = gather
    exp.game_mode = "v4"
    exp.reader.qa_candidate_method = "hybrid"
    exp.prepare(train+[val])
    exp.restore(Path(exp.config["selector_init"]),resume=False)
    exp.policy.model.eval()
    frames = exp.cache[val["sample_id"]]["frames"]
    initial = deepcopy(frames)
    exp.log("[val] V5-B/D fixed weights | core and original rule controls")
    exp.evaluate(0,val,mode="core",folder=out/"controls")
    acc.wait_for_everyone()
    exp.evaluate(0,val)
    acc.wait_for_everyone()
    games, stats = {}, {}
    strategies = {"baseline":None, "v5_b":Diversity(exp.reader.encoder),
                  "v5_d":Reconstruction(lambda probe,context: likelihood(exp.policy,probe,context))}
    for name, strategy in strategies.items():
        folder = out/name
        exp.log(f"[val] {name} | {val['sample_id']} | replaying writes")
        callback = distributed(strategy,acc,gather) if strategy else None
        start = monotonic()
        game = SwapGame(frames,exp.score_jobs,mode="v4",compare_memory=callback)
        games[name] = game
        if frames!=initial:
            raise RuntimeError("Frozen frames changed")
        audit = audit_arm(game,games["baseline"])
        acc.wait_for_everyone()
        qa_start = monotonic()
        exp.log(f"[val] {name} | changed={audit['changed_decisions']}/{audit['offers']} "
                f"quotes={len(game.final)} | reading")
        exp.evaluate(0,val,folder=folder,warm_start=True,prepared_game=game)
        acc.wait_for_everyone()
        stats[name] = dict(write_seconds=qa_start-start, read_seconds=monotonic()-qa_start,
                           offers=audit["offers"], changed_decisions=audit["changed_decisions"],
                           matched_probes=audit["matched_probes"], sessions=len(game.summary()["sessions"]),
                           lost=len(audit["lost_ids"]), added=len(audit["added_ids"]))
        if acc.is_main_process:
            write_memory_json(folder,"audit",dict(**audit,limit=LIMIT))
    exp.log("[val] Comparing masked detail recovery across all three final banks")
    start = monotonic()
    probes = diagnose(exp,games,frames,gather,lines)
    if acc.is_main_process:
        # Identical cohort: no bank retrieved the full source text.
        indirect = [p for p in probes if not any(p[n]["exact_text_visible"] for n in games)]
        for name,game in games.items():
            stats[name].update(**diversity_metrics(exp.reader.encoder,game),
                diagnostic_probes=len(probes), indirect_probes=len(indirect),
                exact_text_visible=sum(p[name]["exact_text_visible"] for p in probes),
                mean_logp_gain=fmean(p[name]["gain"] for p in probes) if probes else None,
                indirect_gain=fmean(p[name]["gain"] for p in indirect) if indirect else None)
        write_memory_json(out,"diagnostic",dict(seconds=monotonic()-start, probe_count=len(probes),
                          indirect_count=len(indirect), unit="mean log probability per target token"))
        for r in compare(out,stats,bd=True):
            exp.log(f"[val] {r['arm']} F1={r['answer_f1']:.2f} delta={r['delta_points']:+.2f} "
                    f"cross={r['cross_context']} W/L={r['wins']}/{r['losses']} "
                    f"changed={r['changed_decisions']}")
    acc.wait_for_everyone()
