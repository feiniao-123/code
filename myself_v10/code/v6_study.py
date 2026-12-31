"""V6 fixed-weight reading and cross-event reconstruction, with separate controls."""
from copy import deepcopy
from pathlib import Path
from statistics import fmean
from time import monotonic

import torch

from memoryr2_v1.duo import SwapGame
from memoryr2_v1.memory import write_memory_json
from memoryr2_v1.v5_bd import LIMIT
from memoryr2_v1.v6_fact import callback, dated, held_out, logp, probe_pool, support
from memoryr2_v1.v6_read import ReadAssist, ReadCache, temporal
from v5_bd_study import audit_arm
from v5_study import _questions, _csv, compare


ARMS = ("baseline","v6_time","v6_focus","v6_read","v6_fact")


def diagnose(exp, frames, games, gather, lines):
    """Same held-out targets and queries, excluding their sources in both banks."""
    pool = probe_pool(frames)
    tasks = sorted(k for k in pool if held_out(k))
    core = [(f"core:{i}",t) for i,t in enumerate(frames[-1]["active_claims"])]
    banks = {name:[(u,dated(game.quotes[u])) for u in game.final] for name,game in games.items()}
    acc = exp.acc
    local = []
    for k in tasks[acc.process_index::acc.num_processes]:
        probe = pool[k]
        background = support(probe,core,5)
        base = logp(exp.policy,probe,background)
        item = dict(**probe, core_logp=base, core_support=[u for u,_ in background])
        for name,records in banks.items():
            extra = support(probe,records,3)
            score = logp(exp.policy,probe,background+extra) if extra else base
            item[name] = dict(logp=score, gain=score-base, support=[u for u,_ in extra],
                              stored=k in games[name].final)
        local.append(item)
    rows = sorted(gather(acc,local),key=lambda r:r["dia_id"])
    if [r["dia_id"] for r in rows]!=tasks:
        raise ValueError("Mismatched held-out facts")
    used = {u for event in games["v6_fact"].events.values()
            for u in event.get("memory_test",{}).get("probes",{})}
    if any(held_out(u) for u in used):
        raise ValueError("Held-out target scored at write time")
    if acc.is_main_process:
        lines(exp.out/"fact_reconstruction.jsonl",rows)
        changed = [r for r in rows if r["baseline"]["support"]!=r["v6_fact"]["support"]]
        write_memory_json(exp.out,"diagnostic",dict(
            eligible_final=len(pool), distinct_write_targets=len(used), held_out=len(tasks),
            changed_support=len(changed), source_excluded=True,
            mean_delta_changed=fmean(r["v6_fact"]["gain"]-r["baseline"]["gain"] for r in changed)
                               if changed else None,
            unit="mean log probability per statement token"))
    return rows


def metrics(out, stats, probes):
    base = _questions(out/"baseline")
    valid = [k for k,r in base.items() if r["category"]!=5 and str(r["reference"] or "").strip()]
    groups = dict(all=valid,
                  temporal=[k for k in valid if temporal(base[k]["question"])],
                  cross_session=[k for k in valid if base[k]["cross_session_recall"] is not None],
                  base_full_context=[k for k in valid if base[k]["expected_evidence"] and
                                     base[k]["context_evidence_recall"]==1],
                  base_perfect=[k for k in valid if base[k]["answer_f1"]==1])
    groups["base_full_context_zero"] = [k for k in groups["base_full_context"] if base[k]["answer_f1"]==0]
    slices = []
    for arm in ARMS:
        rows = _questions(out/arm)
        reads = [r.get("read_assist",{}) for r in rows.values()]
        bank = "v6_fact" if arm=="v6_fact" else "baseline"
        for group,keys in groups.items():
            deltas = [rows[k]["answer_f1"]-base[k]["answer_f1"] for k in keys]
            slices.append(dict(arm=arm, group=group, n=len(keys),
                f1=100*fmean(rows[k]["answer_f1"] for k in keys) if keys else None,
                delta_points=100*fmean(deltas) if keys else None,
                citation_f1=100*fmean(rows[k]["citation_f1"] for k in keys) if keys else None,
                wins=sum(d>0 for d in deltas), losses=sum(d<0 for d in deltas),
                perfect=sum(rows[k]["answer_f1"]==1 for k in keys)))
        stats[arm].update(
            applied=sum(r.get("applied",False) for r in reads),
            answers_reused=sum(r.get("answer_reused",False) for r in reads),
            selected=sum(bool(r.get("selected")) for r in reads),
            invalid_selections=sum(r.get("selection_status")=="invalid" for r in reads),
            dated_questions=sum(bool(r.get("hints")) for r in reads),
            over_budget=sum(r.get("over_budget",False) for r in reads),
            answerable_citation_f1=100*fmean(rows[k]["citation_f1"] for k in valid),
            perfect_retained=sum(rows[k]["answer_f1"]==1 for k in groups["base_perfect"]),
            perfect_base=len(groups["base_perfect"]), held_out=len(probes),
            with_support=sum(bool(p[bank]["support"]) for p in probes),
            fact_logp_gain=fmean(p[bank]["gain"] for p in probes) if probes else None)
    time, focus, both = [_questions(out/a) for a in ARMS[1:4]]
    for k in base:
        audit = both[k]["read_assist"]
        if (audit["hints"]!=time[k]["read_assist"]["hints"] or
                audit["selected"]!=focus[k]["read_assist"]["selected"]):
            raise ValueError("Different cues across read ablations")
    _csv(out/"subgroups.csv",slices)
    return compare(out,stats,v6=True)


@torch.no_grad()
def run_v6(exp, train, val, gather, lines):
    acc, out = exp.acc, exp.out
    exp.gather = gather
    exp.game_mode = "v4"
    exp.reader.qa_candidate_method = "hybrid"
    exp.prepare(train+[val])
    exp.restore(Path(exp.config["selector_init"]),resume=False)
    exp.policy.model.eval()
    frames = exp.cache[val["sample_id"]]["frames"]
    initial = deepcopy(frames)
    exp.log("[val] V6 frozen weights | core and rule controls")
    exp.evaluate(0,val,mode="core",folder=out/"controls")
    acc.wait_for_everyone()
    exp.evaluate(0,val)
    acc.wait_for_everyone()
    games, stats, selections = {}, {}, {}
    cache = ReadCache()
    for arm in ARMS:
        assist = None
        start = monotonic()
        exp.log(f"[val] {arm} | {val['sample_id']}")
        if arm=="baseline":
            game = games[arm] = exp.play_duo(frames)
        elif arm=="v6_fact":
            score = callback(frames,lambda p,c:logp(exp.policy,p,c),acc,gather)
            game = games[arm] = SwapGame(frames,exp.score_jobs,mode="v4",compare_memory=score)
        else:
            game = games["baseline"]
            assist = ReadAssist(arm[3:],selections)
        if frames!=initial:
            raise ValueError("Frozen trajectory changed")
        audit = audit_arm(game,games["baseline"])
        acc.wait_for_everyone()
        read_start = monotonic()
        if assist is None:
            exp.log(f"[val] {arm} | matched={audit['matched_probes']}/{audit['offers']} "
                    f"changed={audit['changed_decisions']} retained={len(game.final)}")
        exp.evaluate(0,val,folder=out/arm,warm_start=True,prepared_game=game,read_assist=assist,
                     read_cache=None if arm=="v6_fact" else cache)
        acc.wait_for_everyone()
        stats[arm] = dict(write_seconds=0. if assist else read_start-start,
                          read_seconds=monotonic()-read_start, offers=audit["offers"],
                          changed_decisions=audit["changed_decisions"], matched_probes=audit["matched_probes"],
                          added=len(audit["added_ids"]), lost=len(audit["lost_ids"]))
        if acc.is_main_process:
            write_memory_json(out/arm,"audit",dict(**audit,limit=LIMIT,shared_writes=bool(assist)))
    exp.log("[val] V6 | reconstructing held-out facts without their original records")
    probes = diagnose(exp,frames,games,gather,lines)
    if acc.is_main_process:
        for r in metrics(out,stats,probes):
            exp.log(f"[val] {r['arm']} F1={r['answer_f1']:.3f} delta={r['delta_points']:+.3f} "
                    f"W/L={r['wins']}/{r['losses']} perfect={r['perfect_retained']}/{r['perfect_base']} "
                    f"cross={r['cross_context']} assisted={r['applied']}")
    acc.wait_for_everyone()
