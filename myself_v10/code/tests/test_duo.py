import copy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from accelerate import Accelerator
from transformers import Qwen2Config, Qwen2ForCausalLM

from train_retention import Experiment, run, load_config, merge_config, validate, read_rows, gather
from selector_sft import run_sft
from memoryr2_v1.memory import MemoryBank
from memoryr2_v1.policy import MultiRolePolicy
from memoryr2_v1.retention_rl import (capture_frame, items, play, eligible, training_plan,
                                      relative_loss, prior, pair_reward, decision_prompt)
from memoryr2_v1.shared_lora import JointQwen

HERE = Path(__file__).resolve().parents[1]


def config():
    c = {}
    for filename in ("train", "independent_2080", "retention_rl"):
        c = merge_config(c, load_config(HERE / "configs" / (filename + ".json")))
    return c


def conversation(sample):
    return dict(sample_id=sample, questions_by_last_chunk={}, chunks=[
        dict(session_id=i, chunk_sign=i, session_time="Monday", turns=[
            dict(dia_id=f"d{i}:1", speaker="Alex", text="I recently adopted Pepper from a shelter."),
            dict(dia_id=f"d{i}:2", speaker="Max", text="We went camping near Seattle on July 8."),
            dict(dia_id=f"d{i}:3", speaker="Alex", text="I bought glasses.")]) for i in (1, 2)],
        questions=[dict(question="Where did Max camp?", answer="Seattle", evidence_ids=["d1:2"],
                        last_evidence_chunk=1, category=1, has_complete_evidence=True, qa_sign=5),
                   dict(question="Which dog?", answer="Pepper", evidence_ids=["d1:1", "d2:1"],
                        last_evidence_chunk=2, category=2, has_complete_evidence=True, qa_sign=6)])


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text, **kwargs):
        return list(text.encode())

    def apply_chat_template(self, messages, **kwargs):
        return self.encode(messages[0]["content"])


class Encoder:
    def cached(self, text):
        return torch.ones(1)


from train_retention import lines,report
from duo_training import DuoMixin, exchange_reward, sample_swaps
from memoryr2_v1.duo import SwapGame, joint


class TestDuo(unittest.TestCase):
    def test_budget_and_competitor(self):
        def frame(i,count):
            return dict(cap=10,removed=[],active_claims=["Ada attends class."],candidates=[
                dict(dia_id=f"d{i}:{j}",session_id=i,session_time="",cost=5,priority=1.,
                     text=f"Ada: group {i} number {j}.") for j in range(count)])
        prompts=[]
        def score(role,jobs):
            if role=="manager":
                prompts.extend(jobs.values())
            return dict.fromkeys(jobs,1.)
        g=SwapGame([frame(1,2),frame(2,4)],score)
        self.assertEqual(len(g.offers),4)
        self.assertTrue(all("group 1" in t and "group 2" in t for t in prompts[:2]))
        self.assertEqual(g.size(g.final),10)
        for offer in g.offers:
            l,r=g.contrast(offer)
            self.assertIn(offer[1],[q.dia_id for q in r])
            self.assertEqual(sum(q.cost for q in l),10)
        self.assertEqual(joint([2.,1.,3.],False),joint([2.,1.,-3.],True))

    def test_retraction_and_tie(self):
        q=dict(dia_id="d1:2",session_id=1,session_time="",text="Ada: at noon",cost=2,priority=1)
        frames=[dict(cap=2,removed=[],active_claims=[],candidates=[q]),
                dict(cap=2,removed=[],active_claims=[],candidates=[dict(q,dia_id="d2:2")]),
                dict(cap=2,removed=["d2:2"],active_claims=[],candidates=[])]
        g=SwapGame(frames,lambda role,jobs:dict.fromkeys(jobs,1.))
        self.assertIsNone(g.contrast(g.offers[0]))
        self.assertNotIn("d2:2",g.final)
        row=dict(context_evidence_ids=[],citation_f1=0.,answer_f1=0.)
        self.assertEqual(sum(exchange_reward(dict(evidence_ids=["d1:2"]),row,row).values()),0.)

    def test_tiny_both_roles(self):
        with TemporaryDirectory() as d:
            self.exercise(Path(d),Accelerator(cpu=True))

    def test_v4_end_to_end(self):
        with TemporaryDirectory() as d:
            self.exercise(Path(d),Accelerator(cpu=True),v4=True)

    def exercise(self,path,acc,v4=False):
        class Duo(DuoMixin,Experiment):
            pass
        torch.manual_seed(29)
        cfg=dict(config(),output_dir=str(path),learning_rate=.0005,duo=True,data_dir=str(path/"data"))
        cfg["retention_training"].update(competition=True,patience=5,curriculum=[],prompt_limit=768)
        if v4:
            cfg["v4"]=True
        validate(cfg)
        base = Qwen2ForCausalLM(Qwen2Config(vocab_size=256, hidden_size=16, intermediate_size=32,
                                           num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                                           max_position_embeddings=512, tie_word_embeddings=True,
                                           bos_token_id=1, eos_token_id=2, pad_token_id=0, use_cache=False))
        def make(model, config):
            joint = JointQwen(model, dict(source_rank=8, private_rank=8, shared_rank=0,
                                         targets=["q_proj", "v_proj"], logit_block=2, scale=2.))
            joint.snapshot_reference()
            return joint
        with patch("memoryr2_v1.policy.AutoTokenizer.from_pretrained", return_value=Tokenizer()), \
             patch("memoryr2_v1.policy.AutoModelForCausalLM.from_pretrained", return_value=base), \
             patch.object(JointQwen, "from_roles", side_effect=make):
            policy = MultiRolePolicy(cfg, acc)
        exp = Duo(cfg, acc, policy, Encoder())
        e = exp.reader
        def extract(sample, chunk, prev):
            sid = chunk["session_id"]
            fact = dict(fact_id=f"{sample}-{sid}", dia_id=f"d{sid}:1", session_id=sid,
                        fact_text="Alex owns a dog.", fact=dict(subject="Alex", predicate="owns", object="a dog",
                        attributive=0, adverbial=0, complement=0))
            return [fact], 1., 1., dict(detail_hits=0, detail_total=0, contradictions=0)
        e.extract_session = extract
        e._generate = lambda prompt, role: ('{"operation":"ADD"}' if role == "manager"
                                           else '{"selected_memory_ids":[]}')
        e._generate_input_ids = lambda *args: ([], [], '{"selected_memory_ids":[1]}')
        e._generate_qa = lambda inputs: [json.dumps({"answer":"Seattle" if "Seattle" in bytes(x).decode() else "no",
                                                     "citations":[]}) for x in inputs]
        train, val = [conversation("train")], conversation("val")
        before = {k:v.detach().clone() for k,v in policy._unwrapped().named_parameters()}

        for role in ("matcher","manager"):
            folder=path/"data"/role
            folder.mkdir(parents=True,exist_ok=True)
            if acc.is_main_process:
                for split in ("train","validation"):
                    rows=read_rows(HERE.parent/"duo_sft"/role/(split+".jsonl"))
                    audit=read_rows(HERE.parent/"duo_sft"/role/"audit.jsonl")
                    if split=="validation":
                        group=next(x["group"] for x in audit if x["split"]==split)
                        group_rows=[x for x in audit if x["split"]==split and x["group"]==group]
                        rows=[rows[x["line"]-1] for x in group_rows]
                        lines(folder/"audit.jsonl",[dict(x,line=i+1) for i,x in enumerate(group_rows)])
                    lines(folder/(split+".jsonl"),rows[:4])
        acc.wait_for_everyone()
        exp.out=path/"warm"
        exp.sft_duo(1,gather)
        cfg["selector_init"]=str(exp.out)
        exp.out=path
        model=policy._unwrapped()
        changed={k for k,v in model.named_parameters() if not torch.equal(v,before[k])}
        self.assertTrue(changed)
        self.assertEqual({k.split(".private.")[1].split(".")[0] for k in changed},{"manager","matcher"})
        model.snapshot_reference()
        offer=(1,"d2:1",["d1:1"],["New event on May 5","Old news","A old B new"],False,0.)
        if v4:
            offer[3].append("A new B old")
        snapshot={k:p.detach().clone() for k,p in exp.params.items()}
        update=exp.step(offer,1.,1.)
        self.assertTrue(all(v>0 for v in update["grad_norm"].values()))
        for role in ("manager","matcher"):
            self.assertTrue(any(not torch.equal(p,snapshot[k]) for k,p in exp.params.items() if f".private.{role}." in k))
        if acc.is_main_process:
            exp.build(train[0])
            exp.build(val)
        acc.wait_for_everyone()
        with patch("frozen_v2.verified_core",return_value=path/"core"), patch("frozen_v2.HASHES",{"train.json":"","val.json":""}):
            if v4:
                from v5_study import run_study
                exp.out=path/"v5"
                run_study(exp,train,val,gather,lines)
                summary=load_config(exp.out/"comparison.json")
                self.assertEqual([r["arm"] for r in summary["rows"]],["baseline","v5_a","v5_c"])
                self.assertTrue(summary["identical_baseline_c_writes"])
                self.assertTrue(summary["identical_first_pass"])
                self.assertEqual(summary["optimizer_steps"],0)
                self.assertTrue(all(torch.equal(snapshot[k],p) for k,p in exp.params.items()))
                from v5_bd_study import run_bd
                exp.out=path/"v5_bd"
                run_bd(exp,train,val,gather,lines)
                bd=load_config(exp.out/"comparison.json")
                self.assertEqual([r["arm"] for r in bd["rows"]],["baseline","v5_b","v5_d"])
                self.assertEqual(bd["optimizer_steps"],0)
                self.assertTrue(bd["same_candidates"] and bd["same_core"])
                self.assertGreater(bd["rows"][2]["diagnostic_probes"],0)
                self.assertEqual(summary["rows"][0]["answer_f1"],bd["rows"][0]["answer_f1"])
                from v6_study import run_v6, ARMS
                exp.out=path/"v6"
                run_v6(exp,train,val,gather,lines)
                v6=load_config(exp.out/"comparison.json")
                self.assertEqual(tuple(r["arm"] for r in v6["rows"]),ARMS)
                self.assertTrue(v6["identical_ordered_read_contexts"])
                self.assertEqual(v6["optimizer_steps"],0)
                self.assertEqual(v6["rows"][0]["answer_f1"],bd["rows"][0]["answer_f1"])
                self.assertEqual(v6["rows"][1]["answers_reused"],len(val["questions"]))
                from memoryr2_v1.v6_fact import logp
                role = model.role
                score = logp(policy,dict(speaker="Alex",session_time="Monday",cue="shelter",
                                        dia_id="a",target="I visited a shelter yesterday."),
                             [("b","Max visited the shelter.")])
                self.assertTrue(math.isfinite(score))
                self.assertEqual(role,model.role)
                self.assertTrue(all(torch.equal(snapshot[k],p) for k,p in exp.params.items()))
                exp.out=path/"legacy"
                exp.checkpoint(11)
                cfg["v4_audit"]=str(exp.out/"checkpoint-0011")
                exp.out=path
                exp.run_duo(train,val,0,False,None,gather,lines,report,audit_only=True)
                self.assertEqual(len(load_config(path/"v3_audit/comparison.json")["modes"]),4)
            exp.run_duo(train,val,0,False,None,gather,lines,report)
            self.assertEqual(load_config(path/"best.json")["stage"],"sft_baseline")
            # Controlled offer to exercise the real paired QA reward and joint optimizer.
            f=exp.cache["train"]["frames"]
            for frame in f:
                frame["cap"]=50
            if v4:
                # Each side needs a distinct training question. The shorter "glasses"
                # distractor has none and otherwise takes the only available slot.
                for frame,key in zip(f,("d1:2","d2:1")):
                    frame["candidates"]=[x for x in frame["candidates"] if x["dia_id"]==key]
                    self.assertEqual(len(frame["candidates"]),1)
            def probe(q,view):
                new=any("-qd1-2" in x for x in view.records)
                value=float(new)
                if v4 and q["qa_sign"]==6:
                    value=.5*(1.-value)
                return dict(answer_f1=value,citation_f1=0.,context_evidence_ids=[])
            def score(role,jobs):
                return {k:1. if k=="d1:2" else 3. for k in jobs}
            with patch.object(exp,"play_duo",side_effect=lambda frames:SwapGame(frames,score,"v4" if v4 else "v3")), patch.object(exp,"probe",side_effect=probe):
                result=exp.train_duo(1,train,lines)
            if v4:
                self.assertGreater(result["dual_swaps"],0)
                self.assertLessEqual(result["qa_pairs"],24)
            self.assertTrue(result["updated_steps"])
            exp.checkpoint(1)
            exp.run_duo(train,val,1,True,None,gather,lines,report)
            self.assertTrue((path/"checkpoint-0001/swaps.json").exists())
        if acc.num_processes>1:
            from train_retention import gather as collect
            checksum=sum(p.detach().float().sum().item() for p in exp.params.values())
            self.assertEqual(len(set(collect(acc,[checksum]))),1)


def worker(rank,folder):
    import os
    import torch.distributed as dist
    from accelerate.utils import DistributedDataParallelKwargs
    os.environ.update(LOCAL_RANK=str(rank),RANK=str(rank),WORLD_SIZE="2",LOCAL_WORLD_SIZE="2",
                      MASTER_ADDR="127.0.0.1", MASTER_PORT="29608",ACCELERATE_USE_CPU="true")
    dist.init_process_group("gloo",init_method=(Path(folder)/"group").resolve().as_uri(),rank=rank,world_size=2)
    try:
        acc=Accelerator(cpu=True,kwargs_handlers=[DistributedDataParallelKwargs(
            find_unused_parameters=True,broadcast_buffers=False)])
        assert acc.num_processes==2
        TestDuo().exercise(Path(folder),acc)
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    with TemporaryDirectory() as folder:
        torch.multiprocessing.spawn(worker,args=(folder,),nprocs=2)
