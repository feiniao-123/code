"""Short checks on the actual adapters, before either long stage."""
from collections import Counter
from pathlib import Path
from statistics import fmean
from copy import deepcopy
import json
import torch

from evaluate import Evaluator
from train_retention import gather, lines
from memoryr2_v1 import v10
from memoryr2_v1.memory import MemoryBank, write_memory_json as save
from memoryr2_v1.policy import ActionRecord
from memoryr2_v1.v10_cycle import Cycle,credit
from memoryr2_v1.shared_lora import ROLES


def verify_updates(trainer,folder):
    """One controlled response at a time, no Adam history carried between trials."""
    policy=trainer.policy
    acc=trainer.accelerator
    params=policy._unwrapped().adapter_tensors()
    initial={k:p.detach().cpu().clone() for k,p in params.items()}
    scaler=getattr(acc,"scaler",None)
    saved=deepcopy(scaler.state_dict()) if scaler else None
    results=[]
    def reset():
        with torch.no_grad():
            for k,p in params.items():
                p.copy_(initial[k])
        policy.optimizer.zero_grad(set_to_none=True)
        policy.optimizer.state.clear()
    if policy.optimizer.state:
        raise RuntimeError("Gradient check requires a fresh optimizer")
    try:
        for role in ROLES:
            for sign in (-1,1):
                reset()
                policy._set_adapter(role)
                prompt=policy.encode_prompt("Select one digit for a memory decision: 0 or 1.")
                raw="1"
                if role=="manager":
                    f=dict(dia_id="d2:1",fact_text="Aven booked a studio.",fact=dict(subject="Aven",
                        predicate="booked",object="a studio",attributive=0,adverbial=0,complement=0))
                    local=v10.LocalPrompt(role,f,[],12000)
                    raw='{"operation":"UPDATE","target":2,"retain":false}' if sign<0 else '{"operation":"ADD","target":null,"retain":false}'
                    try:
                        op=json.loads(local.resolve(raw))
                    except ValueError:
                        op={"operation":"INVALID"}
                    ev=MemoryBank("trial",5,None,len,12000).apply(op,f,set(),1,"probe")
                    if bool(ev["error"])!=(sign<0):
                        raise RuntimeError("Unexpected trial write outcome")
                    prompt=policy.encode_prompt(local)
                tokens=policy.tokenizer.encode(raw,add_special_tokens=False)
                def score():
                    policy.model.eval()
                    return policy._response_log_probs(prompt,tokens,False).float()
                before=score()
                key=f"v10-check-{role}-{sign}"
                act=ActionRecord(key,key,role,prompt,tokens,before.tolist(),metadata={})
                if role=="manager" and sign<0:
                    act.metadata["invalid_action"]=True
                    trainer._add_reward(act,"invalid_operation",-trainer.weights["invalid_operation"])
                elif role=="manager":
                    trainer._add_reward(act,"manager_evidence_delta",.2)
                elif role=="qa_reranker":
                    act.metadata["local_branch_advantage"]=sign*.2
                else:
                    credit(act,"verified_transfer" if sign>0 else "unverified_promotion",sign*.2)
                for attempt in range(16):
                    policy.model.train()
                    trainer.update_group([act])
                    if not acc.optimizer_step_was_skipped:
                        break
                after=score()
                delta=float((after-before).mean())
                changed={r for k,p in params.items() if not torch.equal(initial[k],p.detach().cpu())
                            for r in ROLES if ".private."+r+"." in k}
                ok=(changed=={role} and act.metadata.get("group_advantage",0)*sign>0 and
                    act.metadata.get("policy_signal",0)*sign>0 and delta*sign>0 and not acc.optimizer_step_was_skipped)
                results.extend(gather(acc,[dict(role=role,sign=sign,rank=acc.process_index,attempt=attempt+1,
                    advantage=act.metadata.get("group_advantage"),signal=act.metadata.get("policy_signal"),
                    delta_logprob=delta,changed=sorted(changed),ok=ok)]))
                if any(not r["ok"] for r in results):
                    raise RuntimeError("V10 update direction/role failed. See gradient_check.json")
    finally:
        reset()
        if scaler and saved:
            scaler.load_state_dict(saved)
        if acc.is_main_process:
            save(folder,"gradient_check",results)
    acc.print(f"[preflight] {len(results)} signed updates verified, trial weights restored")


def synthetic_eval(trainer,worlds,folder,legacy=False):
    acc=trainer.accelerator
    cfg=trainer.config
    evaluator=Evaluator(cfg,None,trainer.encoder,"joint",None,policy=trainer.policy)
    local=[]
    token=v10.enabled.set(not legacy)
    try:
        for w in worlds[acc.process_index::acc.num_processes]:
            loop=None if legacy else Cycle(trainer.policy,cfg["v10"])
            gold={x["dia_id"] for x in w["gold"]}
            extracted=set()
            final={}
            def capture(index,bank,facts):
                extracted.update(f["dia_id"] for f in facts)
                if index==len(w["chunks"]):
                    final["core"]=bank
                    final["full"]=loop.view(bank) if loop else bank
            evaluator._run_conversation(w,capture_writes=capture,cycle=loop)
            ops=final["core"].operation_history
            errors=sum(bool(x["error"]) for x in ops)
            metrics=dict(sample=w["sample_id"],source_recall=len(extracted&gold)/max(1,len(gold)),
                         invalid=errors/max(1,len(ops)),writes=len(ops),absorbed=loop.stats["absorbed"] if loop else 0)
            for arm,view in final.items():
                if legacy and arm=="full":
                    metrics[arm]=metrics["core"]
                    continue
                rows=evaluator._answer_questions(w["questions"],view,"terminal_memory",variant="reranked")
                metrics[arm]=fmean(x["answer_f1"] for x in rows)
                lines(folder/(w["sample_id"]+"_"+arm+".jsonl"),rows)
            local.append(metrics)
    finally:
        v10.enabled.reset(token)
    allrows=gather(acc,local)
    if acc.is_main_process:
        lines(folder/"worlds.jsonl",allrows)
    return {k:fmean(x[k] for x in allrows) for k in allrows[0] if k!="sample"}


def audit(records):
    counts=Counter()
    for a in records:
        m=a.metadata
        if m.get("requested_operation") or not a.valid or not a.completion_ids:
            continue
        adv=m.get("group_advantage",0.)
        if m.get("invalid_action"):
            counts["invalid"]+=1
            if adv>=0:
                raise RuntimeError("Invalid action without negative advantage: "+a.action_id)
        if m.get("cycle_task")=="review":
            counts["review_actions"]+=1
            counts["review_credit"]+=int(bool(adv))
        if not adv:
            continue
        if m.get("invalid_action") and adv<0 and not m.get("step_skipped") and m.get("policy_signal",0)<0:
            counts["invalid_effective"]+=1
        if m.get("cycle_task")=="review" and not m.get("step_skipped") and m.get("policy_signal",0)*adv>0:
            counts["review_effective"]+=1
        if m.get("step_skipped"):
            counts["skipped"]+=1
        elif m.get("policy_signal",0)*adv>0:
            counts["positive" if adv>0 else "negative"]+=1
            counts["effective_"+a.role]+=1
        else:
            counts["clipped_or_zero"]+=1
    return dict(counts)
