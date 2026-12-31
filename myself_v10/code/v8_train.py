"""Train two independent offline policies on identical SFT decision states."""
from collections import Counter, defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
from statistics import fmean
from accelerate.utils import set_seed
from memoryr2_v1.memory import write_memory_json
from memoryr2_v1.retention import _read_bank
from memoryr2_v1.retention_rl import eligible
from memoryr2_v1.v8 import play, sample, Evidence, counterfactual, rewards
from duo_training import exchange_reward, read
from selector_sft import load_split
from v5_study import _csv
from v7_train import Monitor, shard, sha, save_gate

DATA = Path(__file__).resolve().parent.parent/"v8_sft"


def role_hashes(exp):
    params = dict(exp.policy._unwrapped().named_parameters())
    values = {role:sha({k:v for k,v in params.items() if ".private."+role+"." in k})
              for role in ("extractor","matcher","manager","qa_reranker")}
    workers = exp.gather(exp.acc,[values])
    if any(hashes!=values for hashes in workers):
        raise RuntimeError("Role weights differ across ranks")
    return values


def read_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def test_sft(exp,folder):
    acc = exp.acc
    report = {}
    for role in ("matcher","manager"):
        exp.active_role = role
        rows = load_split(folder/role,"test",exp.policy.tokenizer,exp.cfg["prompt_limit"])
        audit = [x for x in read_lines(folder/role/"audit.jsonl") if x["split"]=="test"]
        local = [(i,int(exp.choice_logits(rows[i][0],False).argmax()))
                 for i in range(acc.process_index,len(rows),acc.num_processes)]
        pred = sorted(exp.gather(acc,local))
        if len(pred)!=len(rows) or len(audit)!=len(rows):
            raise RuntimeError("Incomplete held-out predictions")
        groups, fields, kinds = defaultdict(list),defaultdict(list),defaultdict(list)
        for i,y in pred:
            a = audit[i]
            if a["line"]!=i+1 or a["label"]!=rows[i][1]:
                raise RuntimeError("Misaligned test labels")
            correct = y==a["label"]
            groups[a["group"]].append(correct)
            fields[a["dimension"]].append(correct)
            kinds[a["kind"]].append(correct)
        report[role] = dict(rows=len(rows),strict=fmean(all(v) for v in groups.values()),
                            accuracy=fmean(y==rows[i][1] for i,y in pred),
                            dimensions={k:fmean(v) for k,v in fields.items()},
                            kinds={k:fmean(v) for k,v in kinds.items()})
        exp.log(f"[sft] test {role} accuracy={report[role]['accuracy']:.2%} strict={report[role]['strict']:.2%}")
    if acc.is_main_process:
        write_memory_json(exp.out,"test",report)


class Cached:
    """All ranks score the observed trajectory together. Independent branches use local inference."""
    def __init__(self,exp):
        self.exp = exp
        self.values = {}
        self.distributed = True

    def __call__(self,role,jobs):
        missing = {k:t for k,t in jobs.items() if (role,t) not in self.values}
        if missing:
            fresh = (self.exp.score_jobs(role,missing) if self.distributed else
                     {k:float(self.exp.gap(role,t)) for k,t in missing.items()})
            for k,v in fresh.items():
                if not math.isfinite(v):
                    raise ValueError("Nonfinite intervention score")
                self.values[role,missing[k]] = v
        return {k:self.values[role,t] for k,t in jobs.items()}


def qa_effect(exp,core,game,questions,offer):
    # Common terminal background, not the delayed trajectory reward. At most one question
    # per side, averaging rather than rewarding whichever side has more annotated questions.
    _,k,old,*_ = offer
    others = set(old)
    chosen = []
    for side in ("new","old"):
        for q in questions:
            gold = set(q["evidence_ids"])
            if (k in gold, bool(gold & others)) == (side=="new",side=="old"):
                chosen.append((side,q))
                break
    contrast = game.contrast(offer) if chosen else None
    if not contrast:
        return []
    a,b = [_read_bank(core,quotes) for quotes in contrast]
    rows = []
    for side,q in chosen:
        x,y = exp.probe(q,a),exp.probe(q,b)
        parts = exchange_reward(q,x,y)
        rows.append(dict(side=side,qa_sign=q["qa_sign"],left=x,right=y,parts=parts,delta=sum(parts.values())))
    return rows


def collect(exp,train,lines):
    cfg,acc = exp.config["v8"],exp.acc
    dataset = []
    for j,conv in enumerate(train):
        name = conv["sample_id"]
        cache = exp.cache[name]
        frames = cache["frames"]
        core = exp.bank(cache["banks"][str(len(frames))])
        score = Cached(exp)
        exp.log(f"[train] {name} collecting SFT write decisions")
        game = play(frames,score)
        score.distributed = False
        questions = eligible(conv["questions"],frames)
        index = Evidence(game,questions)
        batch = sample(game,questions,cfg["sample_per_conversation"],exp.config["seed"]+j)
        exp.log(f"[train] {name} {len(batch)} paired replays, observed={dict(Counter(r['key'][0] for r in game.actions))}")
        local = []
        for n in range(acc.process_index,len(batch),acc.num_processes):
            row = batch[n]
            now,future = counterfactual(game,index,row,score,cfg["horizons"])
            qa = qa_effect(exp,core,game,questions,row["offer"])
            delta = fmean(r["delta"] for r in qa) if qa else 0.
            outcome = rewards(now,future,delta,cfg["delayed_weight"])
            local.append(dict(sample=name,seq=n,kind=row["key"][0],session=frames[row["key"][1]]["session_id"],
                              dia_id=row["key"][2],take=row["take"],offer=row["offer"],now=now,
                              future=future,qa=qa,qa_delta=delta,**outcome))
            if len(local)%4==0:
                exp.log(f"[train] {name} replay rank0={len(local)}/{len(batch[::acc.num_processes])}")
        result = sorted(exp.gather(acc,local),key=lambda r:r["seq"])
        if [r["seq"] for r in result]!=list(range(len(batch))):
            raise RuntimeError("Incomplete replay")
        dataset.extend(result)
    if acc.is_main_process:
        lines(exp.out/"replay.jsonl",dataset)
        _csv(exp.out/"rewards.csv",[
            dict(**{k:r[k] for k in ("sample","seq","kind","session","dia_id","take","qa_delta","delayed","A","B")},
                 competitors="|".join(r["offer"][2]),immediate=r["now"]["reward"],
                 token_delta=r["now"]["token_delta"],qa_pairs=len(r["qa"]),horizons=len(r["future"]),
                 reversed=r["A"]*r["B"]<0) for r in dataset])
    if not any(r["A"] or r["B"] for r in dataset):
        raise RuntimeError("No supported train actions")
    exp.log(f"[train] replay={len(dataset)} delayed_nonzero={sum(bool(r['delayed']) for r in dataset)} "
            f"sign_changes={sum(r['A']*r['B']<0 for r in dataset)}")
    # Same optimization states for both arms, including cases with only a delayed signal.
    return [r for r in dataset if r["A"] or r["B"]]


def validate(exp,val,label,epoch,lines,legacy=False):
    acc = exp.acc
    frames = exp.cache[val["sample_id"]]["frames"]
    game = exp.play_duo(frames) if legacy else play(frames,exp.score_jobs)
    folder = exp.out/label
    summary = exp.evaluate(epoch,val,folder=folder,warm_start=epoch==0,prepared_game=game)
    result = []
    if acc.is_main_process:
        # Validation diagnostics are computed after the final selection is fixed.
        info = Evidence(game,eligible(val["questions"],frames)).diagnostics()
        kinds = Counter((r["key"][0],r["take"]) for r in getattr(game,"actions",[]))
        counts = read(folder/"swaps.json")
        write_memory_json(folder,"probes",info)
        lines(folder/"trajectory.jsonl",[dict(session=f["session_id"],ids=ids,tokens=game.size(ids))
                                        for f,ids in zip(frames,game.trace)])
        result.append(dict(path=label,epoch=epoch,answer_f1=summary["answer_f1"],
                           tokens=counts["tokens"],quotes=counts["retained"],swaps=counts["offers"],
                           free_writes=kinds["free",True] if not legacy else None,
                           rejections=kinds["free",False] if not legacy else None,
                           removed_by_review=kinds["hold",False] if not legacy else None,
                           replaced=counts["accepted"],source_recovery=counts["core_missing_restored"],
                           probes=info["total"],recovered=info["recovered"],
                           cross=summary["cross_session_questions_with_all_evidence"]))
    return exp.gather(acc,result)[0]


def reset(exp,lr):
    opt = exp.policy.optimizer
    opt.zero_grad(set_to_none=True)
    opt.state.clear()
    for group in opt.param_groups:
        group["lr"] = lr
    set_seed(exp.config["seed"]+exp.acc.process_index)


def optimize(exp,arm,epoch,data):
    acc = exp.acc
    results = []
    # Single and joint decisions have different gradient shapes. All ranks agree on task kind.
    for joint in (False,True):
        items = [r for r in data if bool(r["offer"][2])==joint]
        for i,scale in shard(len(items),exp.config["seed"]+2*epoch+int(joint),acc.num_processes,acc.process_index):
            r = items[i]
            outcome = exp.step(r["offer"],r[arm],scale)
            if scale:
                results.append(dict(sample=r["sample"],seq=r["seq"],reward=r[arm],**outcome))
    results = exp.gather(acc,results)
    if len(results)!=len(data) or not any(not x["skipped"] and x["reward"] for x in results):
        raise RuntimeError("Missing or skipped RL updates")
    return results


def fit(exp,val,arm,data,initial,scaler,lines):
    acc,cfg = exp.acc,exp.config
    out = exp.out/arm
    exp.restore(exp.out/"sft",resume=False)
    reset(exp,cfg["v8"]["rl_lr"])
    if scaler is not None:
        acc.scaler.load_state_dict(deepcopy(scaler))
    exp.policy._unwrapped().snapshot_reference()
    fingerprint = sha(exp.params)
    initial_roles = role_hashes(exp)
    monitor = Monitor(exp.cfg["patience"])
    monitor.update(initial["answer_f1"],0)
    best = initial
    history = [dict(initial,stale=0)]
    if acc.is_main_process:
        save_gate(out,exp.params,"selector")
        write_memory_json(out,"init",dict(sha256=fingerprint,optimizer_states=len(exp.policy.optimizer.state)))
    for epoch in range(1,cfg["epochs"]+1):
        exp.log(f"[train] V8-{arm} epoch={epoch}/{cfg['epochs']} pairs={len(data)}")
        rows = optimize(exp,arm,epoch,data)
        label = f"{arm}/epoch-{epoch:02}"
        metrics = validate(exp,val,label,epoch,lines)
        improved = monitor.update(metrics["answer_f1"],epoch)
        if improved:
            best = metrics
        history.append(dict(metrics,stale=monitor.stale,skipped=sum(r["skipped"] for r in rows),
                            loss=fmean(r["loss"] for r in rows if not r["skipped"])))
        if acc.is_main_process:
            if improved:
                save_gate(out,exp.params,"selector")
            lines(exp.out/label/"updates.jsonl",rows)
            write_memory_json(out,"history",history)
            write_memory_json(out,"best",dict(**best,stopped_epoch=epoch,early_stop=monitor.stop))
            exp.log(f"[best] V8-{arm} F1={100*best['answer_f1']:.3f} epoch={best['epoch']} stale={monitor.stale}/{monitor.patience}")
        acc.wait_for_everyone()
        if monitor.stop:
            break
    final_roles = role_hashes(exp)
    changed = [k for k in initial_roles if initial_roles[k]!=final_roles[k]]
    if not changed or set(changed)-{"matcher","manager"}:
        raise RuntimeError(f"Unexpected V8-{arm} weight changes: {changed}")
    if acc.is_main_process:
        write_memory_json(out,"audit",dict(initial=initial_roles,last=final_roles,changed=changed,
                          selected_epoch=best["epoch"],ranks=acc.num_processes))
        exp.log(f"[train] V8-{arm} updates verified on {acc.num_processes} ranks: {changed}")
    return best,fingerprint


def compare(root,results):
    _csv(root/"comparison.csv",[dict(arm=k,**v) for k,v in results.items()])
    keyed = {k:{q["qa_sign"]:q for q in read_lines(root/v["path"]/"learned.jsonl")} for k,v in results.items()}
    rows = []
    for sign,base in keyed["v4"].items():
        row = dict(qa_sign=sign,category=base["category"],question=base["question"],reference=base["reference"])
        for arm,batch in keyed.items():
            q = batch[sign]
            row[arm+"_f1"] = q["answer_f1"]
            row[arm+"_prediction"] = q["prediction"]
            row[arm+"_stored"] = "|".join(q["stored_ids"])
            row[arm+"_context"] = "|".join(sorted(set(q["expected_evidence"]) & set(q["context_evidence_ids"])))
        row["B_minus_A"] = row["B_f1"]-row["A_f1"]
        rows.append(row)
    _csv(root/"per_question.csv",rows)


def run_v8(exp,train,val,gather,lines,folder=DATA):
    acc,root,cfg = exp.acc,exp.out,exp.config
    ids = [c["sample_id"] for c in train]
    if not ids or len(set(ids+[val["sample_id"]]))!=len(ids)+1:
        raise ValueError("Training and validation must be disjoint")
    exp.gather = gather
    exp.game_mode = "v4"
    exp.reader.qa_candidate_method = "hybrid"
    exp.prepare(train+[val])
    exp.restore(Path(cfg["selector_init"]),resume=False)
    sources = role_hashes(exp)
    exp.evaluate(0,val,mode="core",folder=root/"controls")
    acc.wait_for_everyone()
    exp.evaluate(0,val)
    acc.wait_for_everyone()
    results = {"v4":validate(exp,val,"v4",0,lines,legacy=True)}
    exp.log("[val] V8 with the original selector, before synthetic training")
    results["v8_initial"] = validate(exp,val,"v8_initial",0,lines)
    # Synthetic examples only. No rollout or benchmark labels enter either supervised loss.
    original = cfg["data_dir"],cfg["learning_rate"]
    cfg.update(data_dir=str(folder),learning_rate=cfg["v8"]["sft_lr"])
    reset(exp,cfg["learning_rate"])
    exp.out = root/"sft"
    exp.sft_duo(cfg["epochs"],gather)
    test_sft(exp,folder)
    cfg["data_dir"],cfg["learning_rate"] = original
    exp.out = root
    exp.restore(root/"sft",resume=False)
    warm = role_hashes(exp)
    if {k for k in warm if warm[k]!=sources[k]}!={"matcher","manager"}:
        raise RuntimeError("Expected SFT to update exactly both selector roles")
    if acc.is_main_process:
        write_memory_json(root/"sft","audit",dict(initial=sources,best=warm,ranks=acc.num_processes))
    exp.policy._unwrapped().snapshot_reference()
    exp.log("[val] V8 with the selected SFT weights")
    results["sft"] = validate(exp,val,"sft/evaluation",0,lines)
    scaler = deepcopy(acc.scaler.state_dict()) if acc.scaler is not None else None
    data = collect(exp,train,lines)
    starts = []
    for arm in ("A","B"):
        results[arm],digest = fit(exp,val,arm,data,results["sft"],scaler,lines)
        starts.append(digest)
    if starts[0]!=starts[1]:
        raise RuntimeError("A/B initial weights differ")
    if acc.is_main_process:
        compare(root,results)
        write_memory_json(root,"comparison",dict(results=results,same_start=starts[0],train=ids,
            validation=val["sample_id"],optimized_pairs=len(data),delayed_nonzero=sum(r["A"]!=r["B"] for r in data)))
        exp.log("[done] V8 "+", ".join(f"{k}={100*r['answer_f1']:.3f}" for k,r in results.items()))
    acc.wait_for_everyone()
