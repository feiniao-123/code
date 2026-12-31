import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from accelerate import Accelerator
from transformers import Qwen2Config, Qwen2ForCausalLM

from test_duo import Tokenizer, Encoder, conversation
import v10_train as v
from memoryr2_v1.policy import ActionRecord
from memoryr2_v1.shared_lora import JointQwen
from memoryr2_v1.v10_cycle import Cycle, credit
from memoryr2_v1.v10 import supported as faithful, LocalPrompt,enabled
from v10_checks import verify_updates, synthetic_eval
from memoryr2_v1.retention import Quote


def action(role,prompt,key,group,metadata=None,**kwargs):
    meta=metadata or {}
    if meta.get("cycle_digit"):
        out="4" if role=="matcher" else "2" if meta.get("cycle_task")=="review" else "1"
    elif role=="extractor":
        index=1 if "d1:1" in prompt else 2
        fact=dict(fact_text="Alex recently adopted Pepper from a shelter.",dia_id=f"d{index}:1",
                  fact=dict(subject="Alex",predicate="adopted",object="Pepper",attributive=0,adverbial=0,complement=0))
        out=json.dumps(dict(facts=[fact]))
    elif role=="manager":
        out='{"operation":"ADD"}'
    elif role=="qa_reranker" and key.endswith(":1"):
        out="invalid"
    else:
        out='{"selected_memory_ids":[]}'
    return ActionRecord(key,group,role,[3,4],[5],[-5.],metadata=dict(meta,completion_text=out))


class V10(unittest.TestCase):
    def setUp(self):
        self.token=enabled.set(True)
        self.addCleanup(enabled.reset,self.token)

    def test_local(self):
        f=dict(fact_text="A arrived.",fact_id="forbidden")
        pool=[dict(memory_id="secret"+str(i),fact_text=str(i),sources=[dict(dia_id="d1:1")]) for i in range(3)]
        p=LocalPrompt("manager",f,pool,12000)
        self.assertNotIn("secret",p)
        self.assertNotIn("forbidden",p)
        self.assertEqual(json.loads(p.resolve('{"operation":"UPDATE","target":2}'))["memory_id"],"secret1")
        for target in ("0","true","4",'"secret1"'):
            with self.assertRaises(ValueError):
                p.resolve('{"operation":"UPDATE","target":'+target+'}')
        self.assertNotIn("secret",p.forced("DELETE"))
        self.assertTrue(faithful(Quote("d1:1","Alex: Guess what? I adopted Pepper.",1,"",5,1),"Alex adopted Pepper."))
        self.assertTrue(faithful(Quote("d1:1","Alex: I've adopted Pepper.",1,"",5,1),"Alex has adopted Pepper."))
        self.assertFalse(faithful(Quote("d1:1","Alex: I adopted 2 dogs.",1,"",5,1),"Alex adopted 3 dogs."))

    def test_data(self):
        cfg=v.config()
        self.assertNotIn("retention_training",cfg)
        self.assertEqual((15,15,5),(cfg["epochs"],cfg["v10"]["sft_epochs"],cfg["v10"]["patience"]))
        sets=[v.synthetic(s) for s in ("train","validation","test")]
        self.assertFalse({r["world"] for r in sets[0]} & {r["world"] for d in sets[1:] for r in d})
        jobs=[v.schedule(sets[0],7,8,i) for i in range(8)]
        self.assertTrue(all(len({row["role"] for row,w in step})==1 for step in zip(*jobs)))
        self.assertCountEqual([id(r) for r in sets[0]],[id(r) for part in jobs for r,w in part if w])
        self.assertEqual({json.loads(r["target"])["operation"] for r in sets[0] if r["task"]=="write"},
                         {"ADD","UPDATE","DELETE","NOOP"})

    def test_no_candidate_shortcut(self):
        ops={}
        for row in v.synthetic("train"):
            if row["task"]=="write":
                count=len(json.loads(row["prompt"].split("Candidates: ")[-1]))
                ops.setdefault(count,set()).add(json.loads(row["target"])["operation"])
        for count in range(1,5):
            self.assertEqual(ops[count],{"ADD","UPDATE","DELETE","NOOP"})

    def test_transfer(self):
        cfg=v.config()
        policy=type("P",(),dict(sample=staticmethod(action)))()
        cycle=Cycle(policy,cfg["v10"],True)
        bank=v.MemoryBank("demo",5,Encoder(),len,1000)
        one,two=conversation("demo")["chunks"]
        one["turns"]=one["turns"][:1]
        two["turns"]=[dict(speaker="Max",text="How is Pepper from the shelter?",dia_id="d2:1")]
        records=[]
        cycle.observe(bank,one,[],None,records)
        self.assertIn("prior_evidence",cycle.annotate(dict(fact_text="Alex adopted Pepper.")))
        cycle.observe(bank,two,[],None,records)
        self.assertEqual(cycle.stats["absorbed"],1)
        self.assertNotIn("d1:1",cycle.live)
        row=next(iter(bank.records.values()))
        self.assertEqual(row["sources"][0]["dia_id"],"d1:1")
        self.assertEqual(len(row["source_actions"]["d1:1"]),3)
        transfer=[r for r in records if r.metadata.get("cycle_task") in ("review","absorb")]
        self.assertEqual(len(transfer),3)
        self.assertTrue(all(r.metadata["cycle_credit"]>0 for r in transfer))
        self.assertLessEqual(cycle.view(bank).tokens_used,bank.budget)
        self.assertFalse(faithful(Quote("d1:1","Alex: I did not adopt Pepper.",1,"",5,1),"Alex did adopt Pepper."))
        self.assertFalse(faithful(Quote("d1:1","Alex: I might adopt Pepper.",1,"",5,1),"Alex might adopt Pepper."))

    def test_delayed_loss_and_retraction(self):
        cfg=v.config()
        policy=SimpleNamespace(sample=action)
        cycle=Cycle(policy,cfg["v10"],True)
        bank=v.MemoryBank("demo",5,Encoder(),lambda _:10,40)
        records=[]
        def append(i,name):
            chunk=dict(session_id=i,chunk_sign=i,session_time="",
                       turns=[dict(dia_id=f"d{i}:1",speaker="Alex",text=f"I visited {name}.")])
            cycle.observe(bank,chunk,[],None,records)
        append(1,"Bristol")
        append(2,"Newark")
        self.assertEqual(set(cycle.live),{"d2:1"})
        self.assertEqual(cycle.size(),10)
        def responds(trainer,q,bank):
            found=any("Bristol" in row["fact_text"] for row in bank.records.values())
            return float(found),float(found),list(bank.records)
        cycle.greedy=responds
        cycle.probe(None,dict(evidence_ids=["d1:1"],qa_sign=99),bank,cycle.view(bank),{})
        self.assertEqual(cycle.probes[0]["swap_delta"],-1)
        self.assertLess(cycle.live["d2:1"].manage.metadata["cycle_credit"],0)
        old=dict(dia_id="d2:1",fact_text="Alex visited Newark.",fact=dict(subject="Alex",predicate="visited",
                 object="Newark",attributive=0,adverbial=0,complement=0))
        mid=bank.apply(dict(operation="ADD"),old,set(),2,"m2")["affected_memory_id"]
        result=bank.apply(dict(operation="DELETE",memory_id=mid),dict(dia_id="d3:2"),{mid},3,"m3")
        self.assertFalse(result["error"])
        append(3,"Bath")
        self.assertEqual(cycle.stats["withdrawn"],1)
        self.assertNotIn("d2:1",cycle.live)

    def test_no_feedback(self):
        cycle=Cycle(SimpleNamespace(sample=action),v.config()["v10"],feedback=False)
        bank=v.MemoryBank("demo",5,Encoder(),len,2000)
        for chunk in conversation("demo")["chunks"]:
            cycle.observe(bank,chunk,[],None,[])
        one=dict(fact_text="Alex adopted Pepper.")
        self.assertEqual(one,cycle.annotate(one))
        self.assertGreater(len(cycle.view(bank).records),0)
        self.assertFalse(bank.records)
        self.assertEqual(cycle.stats["reviews"],0)

    def test_full(self):
        with TemporaryDirectory() as tmp:
            cfg=v.config()
            cfg.update(output_dir=tmp,epochs=6)
            cfg["v10"].update(sft_epochs=1,proposals=2)
            cfg["local_branch_replay"]["anchors_per_conversation"]=0
            cfg["joint_memory"]["future"]["weight"]=0
            acc=Accelerator(cpu=True)
            base=Qwen2ForCausalLM(Qwen2Config(vocab_size=256,hidden_size=16,intermediate_size=32,
                num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=4096,
                tie_word_embeddings=True,bos_token_id=1,eos_token_id=2,pad_token_id=0,use_cache=False))
            def make(model,config):
                joint=JointQwen(model,dict(source_rank=8,private_rank=8,shared_rank=0,
                     targets=["q_proj","v_proj"],logit_block=32,scale=2.))
                joint.snapshot_reference()
                return joint
            with patch("memoryr2_v1.policy.AutoTokenizer.from_pretrained",return_value=Tokenizer()), \
                 patch("memoryr2_v1.policy.AutoModelForCausalLM.from_pretrained",return_value=base), \
                 patch.object(JointQwen,"from_roles",side_effect=make):
                trainer=v.JointTrainer(cfg,acc,Encoder())
            trainer.encoder.cosine=lambda a,b: .8
            initial=v.fingerprints(trainer.policy,acc)
            verify_updates(trainer,Path(tmp)/"smoke")
            self.assertEqual(initial,v.fingerprints(trainer.policy,acc))
            metrics=v.load_config(Path(tmp)/"smoke/gradient_check.json")
            self.assertTrue(len(metrics)==8 and all(x["ok"] for x in metrics))
            def sampled(*args,**kwargs):
                r=action(*args,**kwargs)
                trainer.policy._set_adapter(r.role)
                r.old_log_probs=trainer.policy._response_log_probs(r.prompt_ids,r.completion_ids,False).tolist()
                return r
            trainer.policy.sample=sampled
            trainer.policy.answer_ids_batch=lambda prompts:['{"answer":"Seattle","citations":[]}']*len(prompts)
            train,val=conversation("demo"),conversation("eval")
            for conv in (train,val):
                for chunk in conv["chunks"]:
                    for turn in chunk["turns"]:
                        turn.update(split="train")
                for q in conv["questions"]:
                    conv["questions_by_last_chunk"][q["last_evidence_chunk"]]=[q]
            fake=[dict(prompt="short prompt",target="1",role=r,task=r) for r in v.ROLES]
            worlds=[json.loads((v.DATA/"validation_worlds.jsonl").read_bytes().splitlines()[0])]
            synthetic_eval(trainer,worlds,Path(tmp)/"free")
            def free(*args,legacy=False):
                return dict(core=.1 if legacy else .3,full=.3,source_recall=.2,invalid=0)
            with patch.object(v,"synthetic",return_value=fake),patch.object(v,"synthetic_eval",side_effect=free):
                v.experiment(trainer,[train],val)
            history=v.load_config(Path(tmp)/"rl/history.json")
            self.assertEqual(history[-1]["stale"],5)
            self.assertEqual(history[-1]["epoch"],5)
            self.assertTrue((Path(tmp)/"validation/sft/no_feedback.jsonl").is_file())
            self.assertTrue((Path(tmp)/"rl/epoch-01/demo/rank-00/probes.jsonl").stat().st_size>0)
            self.assertIn("manager",history[1]["changed"])
            self.assertIn("qa_reranker",history[1]["changed"])
