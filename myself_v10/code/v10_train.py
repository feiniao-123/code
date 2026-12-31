"""Online four-role training from the original independent V3 adapters."""
import argparse
from collections import Counter, defaultdict
from datetime import timedelta
import hashlib
import json
import math
from pathlib import Path
from random import Random
from statistics import fmean
import sys
from time import monotonic

CODE=Path(__file__).resolve().parent
sys.path.insert(0,str(CODE/"src"))
BASE=CODE.parent
DATA=BASE/"v10_sft"
OUT=BASE/"outputs_v10"/"study"
ROOT=Path("/data1/beichen/shiyan/memoryr2_v1")
import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, DistributedType, InitProcessGroupKwargs, set_seed
from safetensors.torch import load_file
from evaluate import Evaluator
from train import load_config, merge_config
from prepare_locomo import SPLIT_IDS
from memoryr2_v1.data import get_split_samples, load_locomo
from memoryr2_v1.encoder import TextEncoder
from memoryr2_v1.future_value import training_idf
from memoryr2_v1.memory import MemoryBank, write_memory_json as save
from memoryr2_v1.retention import RetentionStudy
from memoryr2_v1.shared_lora import ROLES
from memoryr2_v1 import v10
from v10_checks import audit,synthetic_eval,verify_updates
from memoryr2_v1.v10_cycle import Cycle, JointTrainer
from train_retention import gather, lines
from v5_study import _csv
from v7_train import Monitor, sha, shard


def config():
    cfg={}
    for name in ("train","independent_2080","v10"):
        cfg=merge_config(cfg,load_config(CODE/"configs"/(name+".json")))
    for role in ROLES:
        src=("qa_reranker_20261214_160941/adapter" if role=="qa_reranker" else
             "memoryr2_fixed_20261211_223016/grpo/checkpoint-0014-validated/"+role)
        cfg[role+"_sft"]=str(ROOT/"outputs"/src)
    cfg.update(model_name_or_path=str(ROOT.parent/"models/Qwen2.5-1.5B"),output_dir=str(OUT),
               data_dir=str(ROOT/"locomo_2train1val7test"),encoder_path=str(ROOT/"models/all-MiniLM-L6-v2"))
    return cfg


def sources(cfg):
    expected=load_config(CODE/"configs/v6_source_hashes.json")
    result={}
    for role in ROLES:
        path=Path(cfg[role+"_sft"])
        result[role]={file:hashlib.sha256((path/file).read_bytes()).hexdigest() for file in expected[role]}
        if result[role]!=expected[role] or load_config(path/"adapter_config.json")["r"]!=8:
            raise ValueError("Unexpected V3 weights "+str(path))
    return result


def samples(cfg):
    data=load_locomo(cfg["data_dir"])
    sets={s:get_split_samples(data,s) for s in ("train","val")}
    for split,rows in sets.items():
        if sorted(c["sample_id"] for c in rows)!=sorted(SPLIT_IDS[split]):
            raise ValueError("Unexpected split "+split)
    return sorted(sets["train"],key=lambda c:c["sample_id"]),sets["val"][0]


def synthetic(split):
    blob=(DATA/(split+".jsonl")).read_bytes()
    spec=load_config(DATA/"manifest.json")["splits"][split]
    if hashlib.sha256(blob).hexdigest()!=spec["sha256"]:
        raise ValueError("Modified split "+split)
    rows=[json.loads(x) for x in blob.splitlines()]
    if Counter(x["role"] for x in rows)!=spec["roles"] or set(spec["roles"])!=set(ROLES):
        raise ValueError("Missing role in "+split)
    return rows


def preflight(cfg):
    for split in ("train","validation","test"):
        synthetic(split)
    sources(cfg)
    samples(cfg)
    for model in ("model_name_or_path","encoder_path"):
        folder=Path(cfg[model])
        if not (folder/"config.json").is_file() or not any(folder.glob("*.safetensors")) and not any(folder.glob("*.bin")):
            raise FileNotFoundError(folder)
    if torch.cuda.device_count()!=cfg["group_size"]:
        raise RuntimeError("Expected 8 visible GPUs, got "+str(torch.cuda.device_count()))
    print("[preflight] 8 GPUs, V3 adapter hashes, splits and SFT data verified")


def fingerprints(policy,acc):
    params=policy._unwrapped().adapter_tensors()
    hashes={}
    for role in ROLES:
        subset={k:p for k,p in params.items() if ".private."+role+"." in k and p.requires_grad}
        if not subset:
            raise ValueError("Frozen or missing role "+role)
        hashes[role]=sha(subset)
    if any(v!=hashes for v in gather(acc,[hashes])):
        raise RuntimeError("DDP replicas diverged")
    return hashes


@torch.no_grad()
def restore(policy,folder):
    params=policy._unwrapped().adapter_tensors()
    saved=load_file(str(folder/"adapter_model.safetensors"))
    if set(params)!=set(saved):
        raise ValueError("Checkpoint role keys mismatch")
    for name,p in params.items():
        if p.shape!=saved[name].shape or not torch.isfinite(saved[name]).all():
            raise ValueError("Invalid tensor "+name)
        p.copy_(saved[name])
    policy._unwrapped().snapshot_reference()
    policy.optimizer.zero_grad(set_to_none=True)
    policy.optimizer.state.clear()


def schedule(rows,seed,world,rank):
    jobs=[]
    for i,role in enumerate(ROLES):
        pool=[r for r in rows if r["role"]==role]
        jobs.extend((pool[j],weight) for j,weight in shard(len(pool),seed+i,world,rank))
    Random(317+seed).shuffle(jobs)
    return jobs


def nll(policy,row,grad):
    policy._set_adapter(row["role"])
    ids=policy.encode_prompt(row["prompt"])
    targets=policy.tokenizer.encode(row["target"],add_special_tokens=False)
    if row["task"] in ("relation","admission","review"):
        if len(targets)!=1:
            raise ValueError("Expected single-token digit")
    else:
        targets=targets+[policy.tokenizer.eos_token_id]
    if len(targets)>policy.max_response_tokens:
        raise ValueError("Supervision truncated")
    # Anchor only unchanged protocols. Never train the old database-ID format.
    setting=policy.config["v10"]
    ref=None
    if grad and row["task"] in ("extract","read"):
        ref=policy._response_log_probs(ids,targets,False,reference=True).detach().float()
    lp=policy._response_log_probs(ids,targets,with_grad=grad).float()
    loss=-lp.mean()
    if ref is not None:
        loss=loss+setting["anchor"]*(lp-ref).square().mean()
    return loss


def sft_eval(policy,acc,rows):
    policy.model.eval()
    part=[(r["role"],r["task"],float(nll(policy,r,False))) for r in rows[acc.process_index::acc.num_processes]]
    tasks=defaultdict(list)
    for role,task,loss in gather(acc,part):
        tasks[role,task].append(loss)
    summary={task:fmean(values) for (_,task),values in tasks.items()}
    summary["macro"]=fmean(fmean(summary[t] for r,t in tasks if r==role) for role in ROLES)
    if not all(map(math.isfinite,summary.values())):
        raise ValueError("Non-finite NLL")
    return summary


def run_sft(trainer,acc,cfg,folder):
    policy=trainer.policy
    setting=cfg["v10"]
    train,val=synthetic("train"),synthetic("validation")
    monitor=Monitor(setting["patience"])
    worlds=[json.loads(l) for l in (DATA/"validation_worlds.jsonl").read_bytes().splitlines()][:8]
    baseline=synthetic_eval(trainer,worlds,folder/"source",legacy=True)
    def utility(stats):
        return .45*stats["core"]+.35*stats["full"]+.2*stats["source_recall"]-.25*stats["invalid"]
    reference=utility(baseline)
    monitor.update(reference,0)
    history=[dict(epoch=0,free=baseline,score=reference,hashes=fingerprints(policy,acc))]
    if acc.is_main_process:
        policy._unwrapped().save_joint(folder/"best")
        save(folder,"history",history)
    acc.wait_for_everyone()
    acc.print(f"[val] original synthetic rollout {baseline}")
    initial=fingerprints(policy,acc)
    for epoch in range(1,setting["sft_epochs"]+1):
        policy.model.train()
        # Rotate auxiliary tasks. Scaling their loss alone largely cancels under Adam.
        def active(idx,row):
            if row["task"] in ("review","relation","admission"):
                return (idx+epoch)%round(1/setting["digit_weight"])==0
            if row["task"]=="absorb":
                return (idx+epoch)%3==0
            return True
        subset=[r for idx,r in enumerate(train) if active(idx,r)]
        jobs=schedule(subset,cfg["seed"]+epoch,acc.num_processes,acc.process_index)
        skipped=0
        losses=[]
        for i,(row,weight) in enumerate(jobs,1):
            policy.optimizer.zero_grad(set_to_none=True)
            for group in policy.optimizer.param_groups:
                group["lr"]=setting["sft_lr"][row["role"]]
            loss=nll(policy,row,True)
            acc.backward(loss*weight)
            acc.clip_grad_norm_(policy.model.parameters(),1.)
            policy.optimizer.step()
            skipped+=int(acc.optimizer_step_was_skipped)
            losses.append(float(loss.detach()))
            if i%100==0 or i==len(jobs):
                acc.print(f"[sft] E{epoch}/{setting['sft_epochs']} step {i}/{len(jobs)} rank0_nll={fmean(losses):.5f}")
        stats=sft_eval(policy,acc,val)
        weights=fingerprints(policy,acc)
        if any(weights[r]==initial[r] for r in ROLES):
            raise RuntimeError("At least one role has not changed during SFT")
        free=synthetic_eval(trainer,worlds,folder/f"validation-{epoch:02d}")
        score=utility(free)
        eligible=(free["core"]>=baseline["core"]-.03 and
                  free["source_recall"]>=baseline["source_recall"]-.08 and
                  free["invalid"]<=max(.05,baseline["invalid"]+.02))
        better=monitor.update(score if eligible else -1.,epoch)
        acc.print(f"[val] SFT E{epoch} generated={free} score={score:.4f} eligible={eligible}")
        history.append(dict(epoch=epoch,train_nll=fmean(gather(acc,[fmean(losses)])),
                            validation=stats,free=free,score=score,eligible=eligible,skipped=skipped,hashes=weights,stale=monitor.stale))
        if acc.is_main_process:
            if better:
                policy._unwrapped().save_joint(folder/"best")
            save(folder,"history",history)
            save(folder,"best",dict(epoch=monitor.best[1],utility=monitor.best[0]))
        acc.print(f"[val] SFT E{epoch} macro_nll={stats['macro']:.6f} best={monitor.best[1]} stale={monitor.stale}")
        acc.wait_for_everyone()
        if monitor.stop:
            break
    restore(policy,folder/"best")
    if fingerprints(policy,acc)!=history[monitor.best[1]]["hashes"]:
        raise ValueError("SFT restore failed")
    if monitor.best[1]==0:
        raise RuntimeError("No SFT checkpoint passed the source baseline. Original retained; expensive RL skipped.")
    test=sft_eval(policy,acc,synthetic("test"))
    if acc.is_main_process:
        save(folder,"test",test)
    for group in policy.optimizer.param_groups:
        group["lr"]=cfg["learning_rate"]


def build_views(e,cfg,val,arm,folder):
    loop=None if arm=="v3" else Cycle(e.policy,cfg["v10"],feedback=arm=="full")
    controls=RetentionStudy(["random","residual"],cfg["v10"]["fraction"],cfg["seed"])
    states={}
    def capture(i,bank,facts):
        chunk=val["chunks"][i-1]
        if arm=="full":
            controls.observe(bank,chunk["turns"],chunk["session_id"],chunk.get("session_time",""))
        if i==len(val["chunks"]):
            if arm=="full":
                states["core"]=bank.export_state()
                states["random"]=controls.view(bank,"random").export_state()
                states["rule"]=controls.view(bank,"residual").export_state()
            states[arm]=(loop.view(bank) if loop else bank).export_state()
            save(folder,arm+"_writes",bank.operation_history)
        if arm=="full" and (i%5==0 or i==len(val["chunks"])):
            print(f"[val] {folder.name} rebuilt {i}/{len(val['chunks'])}")
    token=v10.enabled.set(not (arm=="v3" and folder.name=="source"))
    try:
        e._run_conversation(val,capture_writes=capture,cycle=loop)
    finally:
        v10.enabled.reset(token)
    if loop:
        lines(folder/(arm+"_cycle.jsonl"),loop.trace)
        save(folder,arm+"_stats",dict(loop.stats))
    return states


def validate(trainer,val,tag,summary,paired,extended=False):
    cfg,acc=trainer.config,trainer.accelerator
    root=Path(cfg["output_dir"])
    folder=root/"validation"/tag
    e=Evaluator(cfg,None,trainer.encoder,"joint",None,policy=trainer.policy)
    arms=["full","v3","no_feedback"] if extended else ["full"]
    local=[]
    for arm in arms[acc.process_index::acc.num_processes]:
        local.extend(build_views(e,cfg,val,arm,folder).items())
    states=dict(gather(acc,local))
    scores={}
    coverage={}
    def stages(row):
        gold=set(row["expected_evidence"])
        if not gold or not row["has_complete_evidence"]:
            return None,None,None
        return (int(row["stored_evidence_recall"]==1),
                int(gold<=set(row.get("reranker_candidate_evidence_ids",[]))),
                int(gold<=set(row["context_evidence_ids"])))
    for name,state in sorted(states.items()):
        view=MemoryBank.from_state(state,trainer.encoder,trainer.token_count,trainer.memory_budget)
        part=e._answer_questions(val["questions"][acc.process_index::acc.num_processes],view,
                                 "terminal_memory",variant="reranked")
        rows=sorted(gather(acc,part),key=lambda r:r["qa_sign"])
        valid=[r for r in rows if r["category"]!=5 and str(r["reference"] or "").strip()]
        ids=[r["qa_sign"] for r in valid]
        if len(set(ids))!=len(ids) or len(rows)!=len(val["questions"]):
            raise ValueError("Validation IDs misaligned")
        scores[name]={r["qa_sign"]:r["answer_f1"] for r in valid}
        coverage[name]={r["qa_sign"]:stages(r) for r in valid}
        grounded=[r for r in valid if r["expected_evidence"] and r["has_complete_evidence"]]
        cross=[r for r in grounded if len({k.split(":")[0] for k in r["expected_evidence"]})>1]
        counts={prefix+key:sum(stages(r)[i] for r in subset)
                for prefix,subset in (("all_",grounded),("cross_",cross))
                for i,key in enumerate(("stored","candidate","visible"))}
        summary.append(dict(stage=tag,arm=name,answerable=len(valid),f1=fmean(scores[name].values()),
            citation_f1=fmean(r["citation_f1"] for r in rows),tokens=view.tokens_used,records=len(view.records),
            labeled=len(grounded),cross_count=len(cross),cross_f1=fmean(r["answer_f1"] for r in cross) if cross else None,
            **counts,
            stored=fmean(r["stored_evidence_recall"] for r in grounded) if grounded else None,
            visible=fmean(len(set(r["expected_evidence"])&set(r["context_evidence_ids"]))/
                           len(set(r["expected_evidence"])) for r in grounded) if grounded else None))
        if acc.is_main_process:
            lines(folder/(name+".jsonl"),rows)
            save(folder,name+"_bank",state)
    for q,f in scores["full"].items():
        paired.append(dict(stage=tag,qa_sign=q,**{k:scores.get(k,{}).get(q) for k in
                           ("core","random","rule","full","no_feedback","v3")},delta=f-scores["core"][q],
                           **{arm+"_"+key:coverage[arm][q][i] for arm in ("core","full")
                              for i,key in enumerate(("stored","candidate","visible"))}))
    if acc.is_main_process:
        _csv(root/"comparison.csv",summary)
        _csv(root/"per_question.csv",paired)
    acc.print("[val] "+tag+" "+" ".join(f"{k}={100*fmean(s.values()):.2f}" for k,s in scores.items()))
    return fmean(scores["full"].values())


def rollout(trainer,conv,epoch,folder):
    acc=trainer.accelerator
    key=conv["sample_id"]
    dest=folder/f"epoch-{epoch:02d}"/key/f"rank-{acc.process_index:02d}"
    start=monotonic()
    sessions=[]
    def report(i,stats):
        sessions.append(stats)
        acc.print(f"[train] E{epoch} {key} session {i}/{len(conv['chunks'])} facts={stats['facts']} "+
                  f"quotes={len(trainer.cycle.live)} elapsed={monotonic()-start:.0f}s")
    def update(stage,i,n):
        if stage=="Update LoRA" and (i%100==0 or i==n):
            acc.print(f"[train] E{epoch} {key} update {i}/{n}")
    res=trainer.run_conversation(conv,epoch,session_log=report)
    loop=trainer.cycle
    lines(dest/"cycle.jsonl",loop.trace)
    lines(dest/"probes.jsonl",loop.probes)
    lines(dest/"sessions.jsonl",sessions)
    save(dest,"metrics",res["metrics"])
    save(dest,"core",loop.bank.export_state(include_history=True))
    losses=trainer.update_group(res["records"],progress=update)
    signals=audit(res["records"])
    save(dest,"signals",signals)
    rows=[]
    for a in res["records"]:
        meta=a.metadata
        rows.append(dict(action=a.action_id,role=a.role,reward=a.reward,
                    **{k:meta.get(k) for k in ("write_credit","candidate_advantage","step_skipped","invalid_action","local_output","local_error","policy_signal","cycle_task","cycle_parts","cycle_credit","group_advantage",
                       "reward_components","completion_text","policy_loss","local_branch_advantage","sft_anchor_loss")}))
    lines(dest/"actions.jsonl",rows)
    stats=dict(epoch=epoch,sample=key,rank=acc.process_index,steps=len(losses),
               loss=fmean(losses) if losses else 0.,seconds=round(monotonic()-start,1),**loop.stats,**signals,
               **{r:sum(a["role"]==r and bool(a["group_advantage"]) for a in rows) for r in ROLES})
    if not math.isfinite(stats["loss"]):
        raise ValueError("Non-finite policy loss")
    ranks=gather(acc,[stats])
    for field in ("positive","negative","effective_manager","effective_matcher"):
        if not sum(r.get(field,0) for r in ranks):
            raise RuntimeError("No effective "+field+" signal; inspect signals.json")
    if sum(r.get("invalid",0) for r in ranks) and not sum(r.get("invalid_effective",0) for r in ranks):
        raise RuntimeError("All invalid penalties skipped or clipped")
    if sum(r.get("review_actions",0) for r in ranks) and not sum(r.get("review_effective",0) for r in ranks):
        raise RuntimeError("Review received no advantage")
    acc.print("[train] effective +/- "+" ".join(str(sum(r.get(k,0) for r in ranks)) for k in ("positive","negative")))
    return ranks


def experiment(trainer,train,val):
    cfg,acc,p=trainer.config,trainer.accelerator,trainer.policy
    out=Path(cfg["output_dir"])
    summary,paired,history,activity=[],[],[],[]
    initial=fingerprints(p,acc)
    if acc.is_main_process:
        save(out,"config",cfg)
        save(out,"initial",initial)
    v10.enabled.set(True)
    verify_updates(trainer,out/"preflight")
    if fingerprints(p,acc)!=initial:
        raise RuntimeError("Trial weights leaked into SFT")
    validate(trainer,val,"source",summary,paired,True)
    run_sft(trainer,acc,cfg,out/"sft")
    selected=fingerprints(p,acc)
    verify_updates(trainer,out/"post_sft_check")
    if fingerprints(p,acc)!=selected:
        raise RuntimeError("Trial weights leaked into RL")
    trainer.future_idf=training_idf(train)
    set_seed(cfg["seed"]+acc.process_index)
    monitor=Monitor(cfg["v10"]["patience"])
    previous=fingerprints(p,acc)
    for epoch in range(cfg["epochs"]+1):
        if epoch:
            for conv in train:
                activity.extend(rollout(trainer,conv,epoch,out/"rl"))
                if acc.is_main_process:
                    lines(out/"activity.jsonl",activity)
        hashes=fingerprints(p,acc)
        changed=[r for r in ROLES if hashes[r]!=previous[r]]
        if epoch and not changed:
            raise RuntimeError("No RL adapter update")
        previous=hashes
        label=f"rl_{epoch:02d}" if epoch else "sft"
        score=validate(trainer,val,label,summary,paired,True)
        better=monitor.update(score,epoch)
        history.append(dict(epoch=epoch,full_f1=score,stale=monitor.stale,changed=changed,hashes=hashes))
        if acc.is_main_process:
            if better:
                p._unwrapped().save_joint(out/"rl"/"best")
            if epoch:
                p._unwrapped().save_joint(out/"rl"/"latest")
            save(out/"rl","best",dict(full_f1=monitor.best[0],epoch=monitor.best[1]))
            save(out/"rl","history",history)
        acc.print(f"[best] RL epoch={monitor.best[1]} F1={100*monitor.best[0]:.2f} stale={monitor.stale} changed={changed}")
        acc.wait_for_everyone()
        if monitor.stop:
            break
    restore(p,out/"rl"/"best")
    if fingerprints(p,acc)!=history[monitor.best[1]]["hashes"]:
        raise ValueError("RL restore failed")
    acc.print("[done] Best RL epoch",monitor.best[1])
    acc.wait_for_everyone()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--trial",action="store_true")
    args=parser.parse_args()
    cfg=config()
    if args.check:
        preflight(cfg)
        return
    global OUT
    if args.trial:
        OUT=OUT.parent/"trial"
        cfg["output_dir"]=str(OUT)
    acc=Accelerator(mixed_precision="fp16",kwargs_handlers=[
        DistributedDataParallelKwargs(find_unused_parameters=True,broadcast_buffers=False),
        InitProcessGroupKwargs(timeout=timedelta(hours=12))])
    if acc.distributed_type!=DistributedType.MULTI_GPU or acc.num_processes!=8 or acc.mixed_precision!="fp16":
        raise RuntimeError("Use start_v10.sh with eight CUDA processes")
    if OUT.exists():
        raise FileExistsError(OUT)
    acc.wait_for_everyone()
    if acc.is_main_process:
        OUT.mkdir(parents=True,exist_ok=False)
        before=sources(cfg)
        save(OUT,"source_before",before)
    acc.wait_for_everyone()
    set_seed(cfg["seed"]+acc.process_index)
    train,val=samples(cfg)
    acc.print("[train] Initializing Qwen and four original rank-8 adapters")
    trainer=JointTrainer(cfg,acc,TextEncoder(cfg["encoder_path"]))
    if args.trial:
        initial=fingerprints(trainer.policy,acc)
        verify_updates(trainer,OUT)
        if fingerprints(trainer.policy,acc)!=initial:
            raise RuntimeError("Trial reset mismatch")
    else:
        experiment(trainer,train,val)
    if acc.is_main_process:
        after=sources(cfg)
        if before!=after:
            raise RuntimeError("Source changed")
        save(OUT,"source_after",after)
    acc.wait_for_everyone()
    acc.end_training()


if __name__=="__main__":
    main()
