"""Cooperative residual warm-up and fixed-background exchange training."""
import csv
import json
import math
from pathlib import Path
from random import Random
import torch
from safetensors.torch import save_file
from memoryr2_v1.duo import SwapGame, joint
from memoryr2_v1.memory import write_memory_json
from memoryr2_v1.prompts import encode_chat_prompt
from memoryr2_v1.retention import _read_bank
from memoryr2_v1.retention_rl import eligible
from selector_sft import run_sft


def read(p):
    return json.loads(p.read_bytes())


def sample_swaps(game, questions, limit, rng):
    """Alternate new/old source probes. Use the same question for both arms."""
    sides=[[],[]]
    for offer in game.offers:
        _,k,old,*_=offer
        new_q=[q for q in questions if k in q["evidence_ids"]]
        old_q=[q for q in questions if set(old).intersection(q["evidence_ids"])]
        if (new_q or old_q) and game.contrast(offer):
            if new_q:
                sides[0].append((offer,rng.choice(new_q),"new"))
            if old_q:
                sides[1].append((offer,rng.choice(old_q),"old"))
    for side in sides:
        rng.shuffle(side)
    selected=[]
    seen=set()
    while any(sides) and len(selected)<limit:
        for side in sides:
            if side and len(selected)<limit:
                row=side.pop()
                key=(row[0][1],row[1]["qa_sign"])
                if key not in seen:
                    selected.append(row)
                    seen.add(key)
    rng.shuffle(selected)
    return selected


def exchange_reward(question,left,right):
    gold=set(question["evidence_ids"])
    def coverage(row):
        return len(gold.intersection(row["context_evidence_ids"]))/len(gold)
    return dict(answer=right["answer_f1"]-left["answer_f1"],
                citation=.2*(right["citation_f1"]-left["citation_f1"]),
                context=.3*(coverage(right)-coverage(left)))


def objective(gaps,flip,old,anchor,reward,cfg,clip):
    logit=joint(gaps,flip)
    def logp(s):
        return torch.stack([logit.new_zeros(()),s]).log_softmax(0)
    cur=logp(logit)
    ref=logp(joint(anchor,flip))
    prev=logp(logit.new_tensor(old))
    ratio=(cur-prev).exp()
    # Exact two-action expectation, baseline is the previous policy's expected reward.
    adv=logit.new_tensor([0.,reward])
    adv=adv-(adv*prev.exp()).sum()
    gain=(prev.exp()*torch.minimum(adv*ratio,adv*ratio.clamp(1-clip,1+clip))).sum()
    kl=(cur.exp()*(cur-ref)).sum()
    return cfg['anchor']*kl-gain


class DuoMixin:
    def sft_duo(self,epochs,gather):
        root=self.out
        data=Path(self.config["data_dir"])
        best={}
        for role in ("matcher","manager"):
            self.active_role=role
            self.out=root/role
            self.out.mkdir(parents=True,exist_ok=True)
            self.log(f"[sft] role={role} independent synthetic contrasts")
            self.policy.optimizer.state.clear()
            run_sft(self,epochs,gather,data/role)
            self.restore(self.out,resume=False)
            best[role]=read(self.out/"best.json")
        self.out=root
        if self.acc.is_main_process:
            save_file({k:p.detach().cpu().contiguous() for k,p in self.params.items()},
                      str(root/"selector.safetensors"))
            write_memory_json(root,"best",best)
        self.acc.wait_for_everyone()

    def gap(self,role,text,grad=False):
        self.active_role=role
        ids=encode_chat_prompt(self.policy.tokenizer,text)
        logits=self.choice_logits(ids,grad)
        return logits[1]-logits[0]

    def play_duo(self,frames):
        acc=self.acc
        def score(role,jobs):
            if not jobs:
                return {}
            local=[(k,float(self.gap(role,t))) for k,t in
                   list(jobs.items())[acc.process_index::acc.num_processes]]
            gaps=dict(self.gather(acc,local))
            if gaps.keys()!=jobs.keys() or not all(math.isfinite(x) for x in gaps.values()):
                raise ValueError("Invalid score shards")
            return gaps
        return SwapGame(frames,score)

    def step(self,offer,delta,scale,dry=False):
        # A different number of incumbents is possible per rank. Accumulate locally
        # and synchronize the combined gradient once, after all role forwards.
        _,_,_,prompts,flip,old=offer
        def logits():
            return torch.stack([self.gap(role,p) for role,p in jobs])
        jobs=[("matcher",p) for p in prompts[:-1]]+[("manager",prompts[-1])]
        model=self.policy._unwrapped()
        model.set_reference_mode(True)
        try:
            anchor=logits()
        finally:
            model.set_reference_mode(False)
        gaps=logits().detach().requires_grad_()
        loss=objective(gaps,flip,old,anchor,delta,self.cfg,self.config["clip_epsilon"])
        coeff,=torch.autograd.grad(loss*scale,gaps)
        opt=self.policy.optimizer
        opt.zero_grad(set_to_none=True)
        # Recompute each small graph, finish its backward before switching adapters.
        with self.acc.no_sync(self.policy.model):
            for (role,p),weight in zip(jobs,coeff):
                objective_part=self.gap(role,p,True)*weight
                if dry:
                    objective_part.backward()
                else:
                    self.acc.backward(objective_part)
        grad=[p.grad for p in self.params.values()]
        if any(x is None for x in grad):
            raise RuntimeError("Missing co-training gradient")
        if self.acc.num_processes>1:
            flat=self.acc.reduce(torch.cat([x.reshape(-1) for x in grad]),reduction="mean")
            for x,y in zip(grad,flat.split([x.numel() for x in grad])):
                x.copy_(y.view_as(x))
        if dry:
            checks=[float(torch.stack([p.grad.float().norm() for k,p in self.params.items()
                        if ".private."+role+"." in k]).norm()) for role in ("matcher","manager")]
            opt.zero_grad(set_to_none=True)
            workers=self.gather(self.acc,[checks])
            if not all(math.isfinite(x) and x>0 and math.isclose(x,y,rel_tol=1e-5)
                       for worker in workers for x,y in zip(worker,checks)):
                raise RuntimeError(f"Joint gradient synchronization failed: {workers}")
            if self.acc.is_main_process:
                write_memory_json(self.out,"preflight_exchange",dict(norms=workers,optimizer_steps=0))
                self.log(f"[preflight] joint exchange gradients verified on {len(workers)} ranks")
            return
        norm=self.acc.clip_grad_norm_(self.params.values(),self.cfg["max_grad_norm"])
        norms={role:float(torch.stack([p.grad.float().norm() for k,p in self.params.items()
                             if ".private."+role+"." in k]).norm()) for role in ("matcher","manager")}
        opt.step()
        skipped=self.acc.optimizer_step_was_skipped
        if not skipped and not math.isfinite(float(norm)):
            raise RuntimeError("Nonfinite joint gradient")
        return dict(loss=float(loss.detach()),skipped=bool(skipped),grad_norm=None if skipped else norms)

    def train_duo(self,epoch,train,lines):
        acc=self.acc
        stats=[]
        logs=[]
        self.reader.qa_candidate_method="hybrid"
        for j,conv in enumerate(train):
            name=conv["sample_id"]
            cache=self.cache[name]
            frames=cache["frames"]
            bank=self.bank(cache["banks"][str(len(frames))])
            game=self.play_duo(frames)
            plan=sample_swaps(game,eligible(conv["questions"],frames),self.cfg["qa_pairs_per_conversation"],
                              Random(self.config["seed"]+epoch*1000+j))
            self.log(f"[train] epoch={epoch} {name} swaps={len(game.offers)} probes={len(plan)}")
            local=[]
            for i in range(acc.process_index,len(plan),acc.num_processes):
                offer,q,side=plan[i]
                left,right=[self.probe(q,_read_bank(bank,records)) for records in game.contrast(offer)]
                parts=exchange_reward(q,left,right)
                _,k,old,_,flip,margin=offer
                local.append(dict(slot=i,sample_id=name,dia_id=k,incumbents=old,epoch=epoch,
                    target=side,flip=flip,old_score=margin,qa_sign=q["qa_sign"],keep_old=left,
                    take_new=right,components=parts,reward_delta=sum(parts.values())))
            batch=sorted(self.gather(acc,local),key=lambda x:x["slot"])
            if len(batch)!=len(plan):
                raise ValueError("Missing probe results")
            active=[row for row in batch if abs(row["reward_delta"])>1e-7]
            for start in range(0,len(active),acc.num_processes):
                chunk=active[start:start+acc.num_processes]
                valid=acc.process_index<len(chunk)
                row=chunk[acc.process_index if valid else 0]
                update=self.step(plan[row["slot"]][0],row["reward_delta"],
                                 acc.num_processes/len(chunk) if valid else 0.)
                for result in chunk:
                    result.update(step=len(stats),skipped=update["skipped"],grad_norm=update["grad_norm"])
                stats.append(update)
            logs.extend(batch)
        summary=dict(epoch=epoch,pairs=len(logs),qa_pairs=len(logs),
                     qa_nonzero=sum(bool(x["components"]["answer"]) for x in logs),
                     positive_pairs=sum(x["reward_delta"]>1e-7 for x in logs),
                     negative_pairs=sum(x["reward_delta"]< -1e-7 for x in logs),
                     updated_steps=sum(not x["skipped"] for x in stats),
                     skipped_steps=sum(x["skipped"] for x in stats))
        if acc.is_main_process:
            folder=self.out/f"checkpoint-{epoch:04d}"
            lines(folder/"pairs.jsonl",logs)
            write_memory_json(folder,"training",summary)
            self.log(f"[train] epoch={epoch} probes={len(logs)} positive={summary['positive_pairs']} "
                     f"negative={summary['negative_pairs']} steps={summary['updated_steps']} skipped={summary['skipped_steps']}")
        return summary

    def comparison(self,epoch):
        rows=[]
        best=None
        stale=0
        for stage in ["checkpoint-0000","sft_baseline"]+[f"checkpoint-{i:04d}" for i in range(1,epoch+1)]:
            folder=self.out/stage
            metrics=read(folder/"learned_metrics.json")
            counts=read(folder/"swaps.json") if (folder/"swaps.json").exists() else {}
            row=dict(stage=stage,hybrid=metrics["answer_f1"],citation=metrics["citation_f1"],
                     stored=metrics["coverage"]["all_sources"],
                     cross_context=metrics["cross_session_questions_with_all_evidence"],
                     retained=metrics["quote_count"],tokens=metrics["quote_tokens_mean"],
                     sessions=len(counts.get("sessions",{})) if counts else None,
                     offers=counts.get("offers"),accepted=counts.get("accepted"))
            rows.append(row)
            if stage!="checkpoint-0000":
                if best is None or row["hybrid"]>best["hybrid"]:
                    best,stale=row,0
                else:
                    stale+=1
        with (self.out/"comparison.csv").open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        result=dict(rows=rows,best=best,stale=stale,stop=stale>=self.cfg["patience"],
                    selected_path=self.config["selector_init"] if best["stage"]=="sft_baseline"
                    else str(self.out/best["stage"]))
        write_memory_json(self.out,"comparison",result)
        write_memory_json(self.out,"best",dict(**best,selected_path=result["selected_path"]))
        self.log(f"[best] hybrid={best['stage']} F1={100*best['hybrid']:.2f} stale={stale}/{self.cfg['patience']}")

    def run_duo(self,train,val,epochs,resume,score,gather,lines,report):
        self.gather=gather
        acc,out=self.acc,self.out
        self.reader.qa_candidate_method="hybrid"
        if not score:
            for role in ("matcher","manager"):
                self.active_role=role
                self.preflight()
        self.prepare(train+[val])
        self.restore(Path(self.config["selector_init"]),resume=False)
        self.policy._unwrapped().snapshot_reference()
        if not score:
            from memoryr2_v1.duo import match_prompt,compare_prompt
            core=["Fenn set up the room."]
            new=["Fenn: I set up 19 chairs."]
            old=["Fenn: I set up the room."]+["Fenn: I put out the maps."]*(acc.process_index%2)
            prompts=[match_prompt(core,x) for x in new+old]+[compare_prompt(core,old,new)]
            old_score=joint([float(self.gap("matcher",x)) for x in prompts[:-1]]+
                             [float(self.gap("manager",prompts[-1]))],False)
            self.step((0,None,None,prompts,False,old_score),.5,1.,dry=True)
        if score:
            self.restore(score,resume=False)
            self.evaluate(read(score/"saved.json")["epoch"],val,folder=score/"rescore")
            acc.wait_for_everyone()
            return
        for mode in ("core","random"):
            if not (out/"controls"/(mode+"_metrics.json")).exists():
                self.evaluate(0,val,mode=mode,folder=out/"controls")
            acc.wait_for_everyone()
        if not (out/"checkpoint-0000/learned_metrics.json").exists():
            self.evaluate(0,val)
        acc.wait_for_everyone()
        if not (out/"sft_baseline/learned_metrics.json").exists():
            self.evaluate(0,val,folder=out/"sft_baseline",warm_start=True)
        acc.wait_for_everyone()
        saved=sorted(out.glob("checkpoint-*/saved.json")) if resume else []
        first=read(saved[-1])["epoch"] if saved else 0
        if first>epochs:
            raise ValueError("Requested epoch precedes saved checkpoint")
        if saved:
            self.restore(saved[-1].parent)
        for epoch in range(first,epochs+1):
            dest=out/f"checkpoint-{epoch:04d}"
            if epoch>first:
                stats=self.train_duo(epoch,train,lines)
                if not stats["updated_steps"]:
                    if stats["skipped_steps"]:
                        raise RuntimeError("All exchange updates skipped. Inspect gradient precision.")
                    self.log("[train] No usable signal this epoch. Keeping the previous model.")
                    if acc.is_main_process:
                        write_memory_json(out,"no_signal",stats)
                    break
                self.checkpoint(epoch)
            if not (dest/"learned_metrics.json").exists():
                self.evaluate(epoch,val)
            acc.wait_for_everyone()
            if acc.is_main_process:
                report(out,duo=True)
                self.comparison(epoch)
            acc.wait_for_everyone()
            if read(out/"comparison.json")["stop"]:
                self.log(f"[train] early stop at epoch={epoch}")
                break
