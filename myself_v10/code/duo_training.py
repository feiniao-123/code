"""Cooperative residual warm-up and fixed-background exchange training."""
import csv
import json
import math
from pathlib import Path
from random import Random
import torch
from safetensors.torch import save_file
from memoryr2_v1.duo import SwapGame, joint
from memoryr2_v1.counterfactual import symmetric, keep_value, plan_probes, evaluate_offer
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


def objective(gaps,flip,old,anchor,reward,cfg,clip,score_fn=joint):
    logit=score_fn(gaps,flip)
    def logp(s):
        return torch.stack([logit.new_zeros(()),s]).log_softmax(0)
    cur=logp(logit)
    ref=logp(score_fn(anchor,flip))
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

    def score_jobs(self, role, jobs):
        acc=self.acc
        if not jobs:
            return {}
        local=[(k,float(self.gap(role,t))) for k,t in
               list(jobs.items())[acc.process_index::acc.num_processes]]
        gaps=dict(self.gather(acc,local))
        if gaps.keys()!=jobs.keys() or not all(math.isfinite(x) for x in gaps.values()):
            raise ValueError("Invalid score shards")
        return gaps

    def play_duo(self,frames):
        return SwapGame(frames,self.score_jobs,getattr(self,"game_mode","v3"))

    def step(self,offer,delta,scale,dry=False):
        # A different number of incumbents is possible per rank. Accumulate locally
        # and synchronize the combined gradient once, after all role forwards.
        _,_,_,prompts,flip,old=offer
        def logits():
            return torch.stack([self.gap(role,p) for role,p in jobs])
        single=not offer[2] and len(prompts)==1
        score_fn=keep_value if single else symmetric if self.config.get("v4") else joint
        n_match=1 if single else len(prompts)-(2 if score_fn is symmetric else 1)
        jobs=[("matcher" if i<n_match else "manager",p) for i,p in enumerate(prompts)]
        model=self.policy._unwrapped()
        model.set_reference_mode(True)
        try:
            anchor=logits()
        finally:
            model.set_reference_mode(False)
        gaps=logits().detach().requires_grad_()
        loss=objective(gaps,flip,old,anchor,delta,self.cfg,self.config["clip_epsilon"],score_fn)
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
        # A keep/drop minibatch only updates Matcher. All ranks use the same task kind.
        grad=[p.grad for k,p in self.params.items() if not single or ".private.matcher." in k]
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
                             if ".private."+role+"." in k]).norm()) for role in
               (("matcher",) if single else ("matcher","manager"))}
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
            v4=self.config.get("v4",False)
            sampler=plan_probes if v4 else sample_swaps
            plan=sampler(game,eligible(conv["questions"],frames),self.cfg["qa_pairs_per_conversation"],
                              Random(self.config["seed"]+epoch*1000+j))
            self.log(f"[train] epoch={epoch} {name} swaps={len(game.offers)} probes={len(plan)}")
            local=[]
            for i in range(acc.process_index,len(plan),acc.num_processes):
                if v4:
                    offer,tasks=plan[i]
                    _,k,old,_,flip,margin=offer
                    result=evaluate_offer(game,offer,tasks,
                        lambda q,records:self.probe(q,_read_bank(bank,records)),exchange_reward)
                    local.append(dict(slot=i,sample_id=name,dia_id=k,incumbents=old,epoch=epoch,
                        flip=flip,old_score=margin,**result))
                    continue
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
            chunks=[]
            for kind in (("swap","keep") if v4 else ("swap",)):
                subset=[r for r in active if r.get("kind","swap")==kind]
                chunks.extend(subset[i:i+acc.num_processes] for i in range(0,len(subset),acc.num_processes))
            for chunk in chunks:
                valid=acc.process_index<len(chunk)
                row=chunk[acc.process_index if valid else 0]
                update=self.step(plan[row["slot"]][0],row["reward_delta"],
                                 acc.num_processes/len(chunk) if valid else 0.)
                for result in chunk:
                    result.update(step=len(stats),skipped=update["skipped"],grad_norm=update["grad_norm"])
                stats.append(update)
            logs.extend(batch)
        probes=[p for r in logs for p in r.get("probes",[r])]
        summary=dict(epoch=epoch,pairs=len(logs),qa_pairs=len(probes),
                     qa_nonzero=sum(bool(x["components"]["answer"]) for x in probes),
                     positive_pairs=sum(x["reward_delta"]>1e-7 for x in logs),
                     negative_pairs=sum(x["reward_delta"]< -1e-7 for x in logs),
                     updated_steps=sum(not x["skipped"] for x in stats),
                     skipped_steps=sum(x["skipped"] for x in stats))
        if self.config.get("v4"):
            swaps=[x for x in logs if x["kind"]=="swap"]
            summary.update(dual_swaps=len(swaps),keep_drop=len(logs)-len(swaps),
                opposing_effects=sum(x["new_gain"]*x["old_loss"]>0 for x in swaps),
                mean_gain=sum(x["new_gain"] for x in swaps)/len(swaps) if swaps else None,
                mean_loss=sum(x["old_loss"] for x in swaps)/len(swaps) if swaps else None)
            self.log(f"[train] paired swaps={len(swaps)} leave-one-out={len(logs)-len(swaps)}")
        if acc.is_main_process:
            folder=self.out/f"checkpoint-{epoch:04d}"
            lines(folder/"pairs.jsonl",logs)
            write_memory_json(folder,"training",summary)
            self.log(f"[train] epoch={epoch} probes={len(probes)} positive={summary['positive_pairs']} "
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
            if self.config.get("v4"):
                row.update(order_flips=counts.get("order_flips"),forgotten=counts.get("forgotten"),
                           soft_revalued=counts.get("soft_revalued"),
                           context_recall=metrics["answerable_context_evidence_recall"],
                           cross_stored=metrics["cross_session_all_stored_ids"],
                           core_missing_restored=counts.get("core_missing_restored"))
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

    def audit_v3(self,val,source):
        """Record reverse preferences on identical V3 proposals, then replay alternative policies."""
        acc=self.acc
        dest=self.out/"v3_audit"
        epoch=read(source/"saved.json")["epoch"]
        self.restore(source,resume=False)
        try:
            for mode in ("audit","symmetric","matcher","v4"):
                self.game_mode=mode
                folder=dest/mode
                if not (folder/"learned_metrics.json").exists():
                    self.log(f"[val] fixed V3 epoch={epoch} mode={mode}")
                    self.evaluate(epoch,val,folder=folder)
                acc.wait_for_everyone()
            if acc.is_main_process:
                metrics={}
                for mode in ("audit","symmetric","matcher","v4"):
                    summary=read(dest/mode/"learned_metrics.json")
                    metrics[mode]=dict(f1=summary["answer_f1"],citation=summary["citation_f1"],
                        **read(dest/mode/"swaps.json"))
                write_memory_json(dest,"comparison",dict(source=str(source),modes=metrics))
        finally:
            self.game_mode="v4"
            self.restore(Path(self.config["selector_init"]),resume=False)
        acc.wait_for_everyone()

    def run_duo(self,train,val,epochs,resume,score,gather,lines,report,audit_only=False):
        self.gather=gather
        self.game_mode="v4" if self.config.get("v4") else "v3"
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
            if self.config.get("v4"):
                prompts.append(compare_prompt(core,new,old))
                old_score=symmetric([float(self.gap("matcher",x)) for x in prompts[:-2]]+
                                    [float(self.gap("manager",x)) for x in prompts[-2:]],False)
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
        if self.config.get("v4_audit") and not (out/"v3_audit/comparison.json").exists():
            self.audit_v3(val,Path(self.config["v4_audit"]))
        if audit_only:
            self.log(f"[done] fixed-weight comparisons: {out}/v3_audit/comparison.json")
            return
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
