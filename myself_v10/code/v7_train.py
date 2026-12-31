"""Train only the memory read decision. Each rank owns one Qwen and one example per step."""
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from random import Random
from statistics import fmean
from time import monotonic

import torch
from accelerate.utils import set_seed
from safetensors.torch import save_file

from memoryr2_v1.memory import write_memory_json
from memoryr2_v1.v6_read import temporal
from memoryr2_v1.v7_read import (advantage,encode,load_gate,logits,metrics,objective,routes)
from v5_study import _csv
from v7_replay import collect

DATA=Path(__file__).resolve().parent.parent/"v7_sft"


def sha(params):
    h=hashlib.sha256()
    for name,p in sorted(params.items()):
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def save_gate(folder,gate,name="gate"):
    folder.mkdir(exist_ok=True,parents=True)
    tmp=folder/(name+".tmp")
    save_file({k:p.detach().cpu().contiguous() for k,p in gate.items()},str(tmp))
    tmp.replace(folder/(name+".safetensors"))


class Monitor:
    def __init__(self,patience):
        self.patience=patience
        self.best=None
        self.stale=0

    def update(self,value,epoch):
        if not math.isfinite(value):
            raise ValueError("Non-finite validation metric")
        if self.best is None or value>self.best[0]+1e-10:
            self.best=(value,epoch)
            self.stale=0
            return True
        self.stale+=1
        return False

    @property
    def stop(self):
        return self.stale>=self.patience


def shard(n,seed,world,rank):
    """Every real sample exactly once. Zero-gradient padding keeps DDP in lockstep."""
    order=list(range(n))
    Random(seed).shuffle(order)
    for start in range(0,n,world):
        part=order[start:start+world]
        yield (part[rank] if rank<len(part) else part[0],world/len(part) if rank<len(part) else 0.)


def synthetic(folder,split):
    rows=[json.loads(x) for x in (folder/(split+".jsonl")).read_bytes().splitlines()]
    meta=json.loads((folder/"manifest.json").read_bytes())["splits"][split]
    if (not rows or len(rows)!=meta["rows"] or
            hashlib.sha256((folder/(split+".jsonl")).read_bytes()).hexdigest()!=meta["sha256"]):
        raise ValueError("Invalid SFT split: "+split)
    return rows


def sft_metrics(rows,scores):
    groups=defaultdict(list)
    skills=defaultdict(list)
    for r,s in zip(rows,scores,strict=True):
        ok=int(s[1]>s[0])==r["label"]
        groups[r["group"]].append(ok)
        skills[r["skill"]].append(ok)
    if any(len(g)!=4 for g in groups.values()):
        raise ValueError("Incomplete memory counterfactual group")
    loss=torch.nn.functional.cross_entropy(torch.tensor(scores,dtype=torch.float32),
                                            torch.tensor([r["label"] for r in rows]))
    return dict(accuracy=fmean(x for g in groups.values() for x in g),
                group_accuracy=fmean(all(g) for g in groups.values()),val_loss=float(loss),
                refine_rate=fmean(s[1]>s[0] for s in scores),
                recall_keep=fmean(s[0]>=s[1] for r,s in zip(rows,scores) if r["label"]==0),
                recall_refine=fmean(s[1]>s[0] for r,s in zip(rows,scores) if r["label"]==1),
                by_skill={k:fmean(v) for k,v in skills.items()})


class Training:
    def __init__(self,exp,gather,lines):
        self.exp,self.gather,self.lines=exp,gather,lines
        self.cfg=exp.config["read_training"]
        self.acc,self.policy=exp.acc,exp.policy
        self.model=self.policy._unwrapped()
        self.optim=self.policy.optimizer
        self.epochs=exp.config["epochs"]
        self.seed=exp.config["seed"]
        self.sources={k:p for k,p in self.model.named_parameters() if ".private." in k and k not in exp.gate}
        if {id(p) for g in self.optim.param_groups for p in g["params"]}!={id(p) for p in exp.gate.values()}:
            raise RuntimeError("Optimizer must own only gate tensors")

    def predict(self,inputs):
        acc=self.acc
        local=[(i,logits(self.policy,self.exp.digits,inputs[i]).tolist())
               for i in range(acc.process_index,len(inputs),acc.num_processes)]
        answers=sorted(self.gather(acc,local))
        if [i for i,_ in answers]!=list(range(len(inputs))) or any(
                not math.isfinite(x) for _,s in answers for x in s):
            raise RuntimeError("Invalid prediction shards")
        return [s for _,s in answers]

    def probabilities(self,inputs):
        scores=torch.tensor(self.predict(inputs),dtype=torch.float32)
        return (scores/self.cfg["temperature"]).softmax(1)[:,1].tolist()

    def reset(self,lr):
        self.optim.zero_grad(set_to_none=True)
        self.optim.state.clear()
        for group in self.optim.param_groups:
            group["lr"]=lr
        set_seed(self.seed+self.acc.process_index)

    def epoch(self,name,epoch,ids,targets,reference=None):
        acc=self.acc
        losses=[]
        steps=skipped=0
        count=math.ceil(len(ids)/acc.num_processes)
        for step,(idx,scale) in enumerate(shard(len(ids),self.seed+epoch,acc.num_processes,acc.process_index),1):
            self.optim.zero_grad(set_to_none=True)
            scores=logits(self.policy,self.exp.digits,ids[idx],grad=True)
            if reference is None:
                # Small smoothing keeps REFINE gradients usable after SFT.
                loss=torch.nn.functional.cross_entropy(scores[None],targets[idx:idx+1],label_smoothing=.05)
            else:
                loss=objective(scores,reference[idx],targets[idx],self.cfg)
            acc.backward(loss*scale)
            norm=acc.clip_grad_norm_(list(self.exp.gate.values()),self.cfg["grad_clip"])
            self.optim.step()
            if acc.optimizer_step_was_skipped:
                skipped+=1
            else:
                if not math.isfinite(float(norm)) or not math.isfinite(float(loss.detach())):
                    raise RuntimeError("Non-finite gate update")
                steps+=1
                if scale:
                    with torch.no_grad():
                        prob=float((scores/self.cfg["temperature"]).softmax(0)[1])
                        gain=prob*float(targets[idx]) if reference is not None else 0.
                    losses.append((float(loss.detach()),prob,gain))
            if step%50==0 and step<count:
                self.exp.log(f"[train] {name} epoch={epoch}/{self.epochs} step={step}/{count}")
        losses=self.gather(acc,losses)
        if not losses:
            raise RuntimeError("All updates skipped")
        values,probs,gains=zip(*losses)
        return dict(train_loss=fmean(values),updates=steps,skipped=skipped,
                    train_p_refine=fmean(probs),train_expected_gain=fmean(gains) if reference is not None else None)

    def fit(self,name,ids,targets,evaluate,reference=None):
        folder=self.exp.out/name
        monitor=Monitor(self.cfg["patience"])
        history=[]
        sft=reference is None
        prefix="[sft]" if sft else "[train]"
        initial=sha(self.exp.gate)
        untouched=sha(self.sources)
        for epoch in range(self.epochs+1):
            start=monotonic()
            training=self.epoch(name,epoch,ids,targets,reference) if epoch else {}
            quality,details=evaluate()
            metric=quality["group_accuracy" if sft else "answer_f1"]
            # Include the common SFT start as epoch zero for both RL arms.
            better=monitor.update(metric,epoch) if epoch or not sft else False
            record=dict(epoch=epoch,**training,**quality,stale=monitor.stale,
                        best_epoch=monitor.best[1] if monitor.best else None,seconds=monotonic()-start)
            history.append(record)
            if self.acc.is_main_process:
                write_memory_json(folder,"history",history)
                if details:
                    self.lines(folder/f"epoch_{epoch:02d}.jsonl",details)
                if better:
                    save_gate(folder,self.exp.gate)
                    write_memory_json(folder,"best",record)
                msg=(f"groups={metric:.2%} acc={quality['accuracy']:.2%} val_loss={quality['val_loss']:.4f}"
                     if sft else f"F1={metric:.3f} delta={quality['delta_points']:+.3f} "
                     f"W/L={quality['wins']}/{quality['losses']} perfect={quality['perfect_retained']}")
                self.exp.log(f"{prefix} {name} epoch={epoch}/{self.epochs} {msg} "
                             f"refine={quality['refine_rate']:.1%} stale={monitor.stale}/{monitor.patience}"
                             + (f" loss={training['train_loss']:.5f} steps={training['updates']} "
                                f"skipped={training['skipped']}" if epoch else ""))
            self.acc.wait_for_everyone()
            if monitor.stop:
                break
        final=sha(self.exp.gate)
        workers=self.gather(self.acc,[(initial,final,untouched,sha(self.sources))])
        if len(set(workers))!=1 or final==initial or workers[0][3]!=untouched:
            raise RuntimeError("Unsynchronized ranks, unchanged gate or modified source adapters")
        if self.acc.is_main_process:
            save_gate(folder,self.exp.gate,"last")
            write_memory_json(folder,"audit",dict(init=initial,last=final,source_hash=untouched,
                              frozen_verified=True,synchronized_ranks=len(workers),stopped_epoch=epoch,early_stop=monitor.stop,
                              best_epoch=monitor.best[1],updates=sum(r.get("updates",0) for r in history)))
        self.acc.wait_for_everyone()
        load_gate(self.model,folder/"gate.safetensors")
        self.exp.log(f"[best] {name} epoch={monitor.best[1]} metric={monitor.best[0]:.5f}")
        return monitor.best[1]

    def warm(self,folder):
        train,valid=[synthetic(folder,split) for split in ("train","validation")]
        inputs=[encode(self.policy,r) for r in train]
        val_ids=[encode(self.policy,r) for r in valid]
        targets=torch.tensor([r["label"] for r in train],device=self.acc.device)
        self.reset(self.cfg["sft_lr"])
        self.exp.log(f"[sft] memory checks train={len(inputs)} validation={len(valid)} "
                     f"gate={sum(p.numel() for p in self.exp.gate.values())} max_tokens={max(map(len,inputs))}")
        best=self.fit("sft",inputs,targets,lambda:(sft_metrics(valid,self.predict(val_ids)),None))
        test=synthetic(folder,"test")
        result=sft_metrics(test,self.predict([encode(self.policy,r) for r in test]))
        if self.acc.is_main_process:
            write_memory_json(self.exp.out/"sft","test",result)
            write_memory_json(self.exp.out/"sft","dataset",json.loads((folder/"manifest.json").read_bytes()))
        self.exp.log(f"[sft] holdout groups={result['group_accuracy']:.2%} acc={result['accuracy']:.2%}")
        return best

    def compare(self,train,valid,warm_epoch):
        cfg=self.cfg
        inputs=[encode(self.policy,p["state"]) for p in train]
        dev=[encode(self.policy,p["state"]) for p in valid]
        masked={kind:[encode(self.policy,p["state"],kind) for p in valid] for kind in ("quote","all")}
        reference=torch.tensor(self.predict(inputs),device=self.acc.device)/cfg["temperature"]
        warm_hash=sha(self.exp.gate)
        scaler=deepcopy(self.acc.scaler.state_dict()) if self.acc.scaler is not None else None
        summary=[]
        dev_rows={}
        def report(name,probs,epoch=None,mask=False):
            rows=routes(valid,probs)
            stat=metrics(rows)
            summary.append(dict(arm=name,best_epoch=epoch,**stat))
            dev_rows[name]=rows
            self.exp.log(f"[val] {name} F1={stat['answer_f1']:.3f} delta={stat['delta_points']:+.3f} "
                         f"refine={stat['refine_rate']:.1%} W/L={stat['wins']}/{stat['losses']}")
            if self.acc.is_main_process:
                self.lines(self.exp.out/"predictions"/(name+".jsonl"),rows)
            if mask:
                for kind,ids in masked.items():
                    alt=routes(valid,self.probabilities(ids))
                    flips=sum(r["action"]!=a["action"] for r,a in zip(rows,alt))
                    diagnostics.append(dict(arm=name,mask=kind,flips=flips,**metrics(alt)))
                    if self.acc.is_main_process:
                        self.lines(self.exp.out/"masked"/f"{name}_{kind}.jsonl",alt)
        diagnostics=[]
        report("baseline",[0.]*len(dev))
        report("always_read",[1.]*len(dev))
        report("time_rule",[float(temporal(p["state"]["question"])) for p in valid])
        report("sft",self.probabilities(dev),warm_epoch,True)
        rewards=[]
        for p in train:
            a=p["keep"]
            rewards.append(dict(sample=a["sample_id"],qa_sign=a["qa_sign"],
                       delta_f1=p["refine"]["answer_f1"]-a["answer_f1"],
                       delta_citation=p["refine"]["citation_f1"]-a["citation_f1"],
                       protected=advantage(p,cfg,cfg["damage"]),no_damage=advantage(p,cfg,0.)))
        if self.acc.is_main_process:
            _csv(self.exp.out/"rewards.csv",rewards)
        self.exp.log(f"[train] paired memory reads={len(train)} "
                     f"damage cases={sum(r['protected']!=r['no_damage'] for r in rewards)}")
        if not any(r["protected"]!=r["no_damage"] for r in rewards):
            self.exp.log("[train] No damaged perfect answers in train. The two reward arms are identical.")
        def evaluate():
            rows=routes(valid,self.probabilities(dev))
            return metrics(rows),rows
        for name in ("protected","no_damage"):
            load_gate(self.model,self.exp.out/"sft/gate.safetensors")
            if sha(self.exp.gate)!=warm_hash:
                raise RuntimeError("RL warm starts differ")
            self.reset(cfg["rl_lr"])
            if scaler is not None:
                self.acc.scaler.load_state_dict(deepcopy(scaler))
            targets=torch.tensor([r[name] for r in rewards],device=self.acc.device,dtype=torch.float32)
            best=self.fit(name,inputs,targets,evaluate,reference)
            report(name,self.probabilities(dev),best,True)
        if self.acc.is_main_process:
            _csv(self.exp.out/"comparison.csv",summary)
            _csv(self.exp.out/"memory_masks.csv",diagnostics)
            comparison=[]
            for i,r in enumerate(dev_rows["baseline"]):
                entry={k:r[k] for k in ("sample_id","qa_sign","question","reference","scored","temporal",
                                        "cross","full","has_quote","baseline","refined","base_f1","refine_f1")}
                for name,rows in dev_rows.items():
                    if name in ("baseline","always_read"):
                        continue
                    for k in ("action","p_refine","answer_f1","citation_f1"):
                        entry[name+"_"+k]=rows[i][k]
                comparison.append(entry)
            _csv(self.exp.out/"per_question.csv",comparison)
            write_memory_json(self.exp.out,"comparison",dict(rows=summary,train=len(train),
                               warm_start=warm_hash,damage_cases=sum(r["protected"]!=r["no_damage"] for r in rewards),
                               gate_params=self.model.budget["read_gate"],masks=diagnostics))
        self.acc.wait_for_everyone()


def run_v7(exp,gather,lines):
    training=Training(exp,gather,lines)
    best=training.warm(DATA)
    exp.log("[train] preparing matched original / assisted reads with the frozen V4 writer")
    train,valid=collect(exp,gather,lines)
    training.compare(train,valid,best)
