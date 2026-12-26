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


class RLTests(unittest.TestCase):
    def setUp(self):
        self.cfg = config()["retention_training"]
        self.bank = MemoryBank("train", 5, None, len, 200)
        self.conv = conversation("train")
        self.frames = [capture_frame(self.bank, c, [], 0, .25) for c in self.conv["chunks"]]
        self.scores = {q.dia_id: prior(q) for i, q in items(self.frames)}

    def test_gradient_direction(self):
        _, q = items(self.frames)[0]
        for sign in (1, -1):
            logits = torch.tensor([0., 0.], requires_grad=True)
            loss, _, kl = relative_loss(logits, prior(q), 0., q, [-sign, sign], self.cfg, .2)
            loss.backward()
            self.assertLess(sign * logits.grad[1], 0)
            self.assertEqual(kl, 0)

    def test_real_displacement_and_negative_f1(self):
        i, q = items(self.frames)[0]
        scores = {k: -1. for k in self.scores}
        scores["d1:2"] = 1.
        def read(question, bank):
            return dict(answer_f1=float("train-qd1-2" in bank.records))
        row = pair_reward(self.bank, self.frames, scores, (i, q, True), self.conv["questions"], self.cfg, read, 1)
        self.assertEqual(row["terminal_lost"], ["d1:2"])
        self.assertEqual(row["f1_delta"], -1.)
        self.assertLess(row["advantages"][1], 0)
        self.assertAlmostEqual(sum(row["advantages"]), 0.)

    def test_later_retraction_does_not_trigger_qa(self):
        i, q = items(self.frames)[0]
        self.frames[-1]["removed"] = [q.dia_id]
        scores = {k: -1. for k in self.scores}
        r = pair_reward(self.bank, self.frames, scores, (i, q, True), self.conv["questions"], self.cfg,
                        lambda *_: self.fail("Identical terminal states"), 4)
        self.assertIsNone(r["probe"])
        self.assertEqual(r["terminal_gained"], [])

    def test_online_budget_prefix_and_no_label_input(self):
        chunks = copy.deepcopy(self.conv["chunks"])
        chunks[0]["session_evidences"] = ["leak"]
        chunks[0]["turns"][0]["answer"] = "leak"
        first = capture_frame(self.bank, chunks[0], [], 0, .25)
        self.assertEqual(first, self.frames[0])
        self.assertNotIn("leak", decision_prompt(first, items([first])[0][1]))
        trace = []
        play(self.frames, self.scores, trace=trace)
        self.assertEqual(trace[0], [q.dia_id for q in play([first], self.scores)])
        self.assertEqual(len(eligible(self.conv["questions"], [first])), 1)
        for i in (1, 2):
            self.assertLessEqual(sum(q.cost for q in play(self.frames[:i], self.scores)), 50)

    def test_qa_budget_and_cost(self):
        cfg = dict(self.cfg, pairs_per_conversation=4, qa_pairs_per_conversation=2)
        plan = training_plan(self.frames, self.conv["questions"], cfg, 4)
        self.assertEqual(len(plan), 4)
        self.assertEqual(sum(x[2] for x in plan), 2)
        self.frames[0]["core_tokens"] = 100
        i, q = items(self.frames)[0]
        r = pair_reward(self.bank, self.frames, {k:-1. for k in self.scores}, (i,q,False), [], cfg, None, 0)
        self.assertAlmostEqual(r["components"]["cost"], -12 * .25 * q.cost/200)
        self.assertIsNone(r["probe"])

    def test_tiny_qwen_update_resume_and_rescore(self):
        with TemporaryDirectory() as d:
            self.tiny_run(Path(d))

    def test_selector_sft_then_retention(self):
        with TemporaryDirectory() as d:
            self.tiny_run(Path(d), warm=True)

    def test_budget_competition_with_linked_resume(self):
        with TemporaryDirectory() as d:
            self.tiny_run(Path(d), warm=True, dynamic=True)
            result = load_config(Path(d)/"comparison.json")
            self.assertEqual(len(result["rows"]),4)
            self.assertEqual(result["rows"][0]["stage"],"sft_baseline")

    def test_residual_v2_frozen_resume(self):
        with TemporaryDirectory() as d, patch("frozen_v2.verified_core", return_value=Path(d)/"core"), patch("frozen_v2.HASHES", {"train.json":"","val.json":""}):
            self.tiny_run(Path(d), warm=True, dynamic=True, v2=True)
            result=load_config(Path(d)/"comparison.json")
            self.assertTrue(all("supplement" in r for r in result["rows"]))
            self.assertEqual(result["best"]["hybrid"],max(r["hybrid"] for r in result["rows"] if r["stage"]!="checkpoint-0000"))

    def tiny_run(self, path, acc=None, warm=False, dynamic=False, v2=False):
        torch.manual_seed(11)
        acc = acc or Accelerator(cpu=True)
        cfg = dict(config(), output_dir=str(path), learning_rate=.0005)
        cfg["retention_training"].update(curriculum=[1], pairs_per_conversation=3, qa_pairs_per_conversation=2)
        if dynamic:
            cfg["retention_training"].update(competition=True,patience=5,curriculum=[])
        if v2:
            cfg["retention_training"].update(residual_v2=True,citation_weight=.2,context_weight=.3,cross_weight=.15)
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
        exp = Experiment(cfg, acc, policy, Encoder())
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
        if warm:
            folder = path/"warmup"
            folder.mkdir()
            examples = [dict(messages=[dict(role="user", content="Fact: " + fact + ". Keep the date?"),
                                       dict(role="assistant", content=str(i))])
                        for i, fact in enumerate(["June 3", "June"])]
            for split in ("train", "validation"):
                (folder/(split+".jsonl")).write_text("\n".join(map(json.dumps, examples)), encoding="utf-8")
            (folder/"audit.jsonl").write_text("\n".join(json.dumps(dict(split="validation", line=i+1,
                label=i, pair_id="test")) for i in (0,1)), encoding="utf-8")
            exp.out = folder
            # Preserve real Qwen gradients while holding validation predictions flat.
            original_choice = exp.choice_logits
            def fixed_validation(ids, grad):
                return original_choice(ids, True) if grad else torch.tensor([1., 0.])
            with patch.object(exp, "choice_logits", side_effect=fixed_validation):
                run_sft(exp, 15, gather, folder)
            history = load_config(folder/"history.json")
            self.assertEqual([r["no_improvement"] for r in history], [0,0,1,2,3,4,5])
            self.assertTrue(history[-1]["early_stop"])
            self.assertEqual(load_config(folder/"best.json")["epoch"], 1)
            self.assertEqual(load_config(folder/"best.json")["stopped_epoch"], 6)
            exp.restore(folder, resume=False)
            weights = {k: p.detach().clone() for k,p in exp.params.items()}
            self.assertTrue(any(not torch.equal(v, before[k]) for k,v in weights.items()))
            with torch.no_grad():
                for k,p in exp.params.items():
                    p.copy_(before[k])
            policy.optimizer.state.clear()
            exp.out = path
            cfg["selector_init"] = str(folder)
            original_train = exp.train_epoch
            def check_init(epoch, conversations):
                if epoch == 1:
                    self.assertTrue(all(torch.equal(v, weights[k]) for k,v in exp.params.items()))
                    self.assertFalse(policy.optimizer.state)
                return original_train(epoch, conversations)
            exp.train_epoch = check_init
        if v2:
            exp.build(train[0])
            exp.build(val)
            e.extract_session = lambda *a: self.fail("Frozen writer called")
        run(exp, train, val, 1)
        if warm:
            self.assertTrue(load_config(path/"sft_baseline/learned_metrics.json")["warm_start"])
            self.assertFalse(load_config(path/"checkpoint-0000/learned_metrics.json")["warm_start"])
        changed = [k for k,v in policy._unwrapped().named_parameters() if not torch.equal(v, before[k])]
        self.assertTrue(changed)
        self.assertTrue(all(".private.manager." in k for k in changed))
        dest = path/"checkpoint-0001"
        stats = load_config(dest/"training.json")
        self.assertEqual(stats["pairs"], 3)
        self.assertGreater(stats["updated_steps"], 0)
        self.assertEqual(len(read_rows(dest/"pairs.jsonl")), 3)
        self.assertTrue((path/"history.png").is_file())
        self.assertIn("answer_f1_delta_vs_rule", read_rows(dest/"learned.jsonl")[0])
        self.assertEqual(load_config(path/"preflight.json")["optimizer_steps"], 0)
        e.extract_session = lambda *a: self.fail("Writer cache was not reused")
        run(exp, train, val, 2, resume=True)
        self.assertEqual(len((path/"history.csv").read_text().splitlines()), 4)
        run(exp, train, val, 1, score=dest)
        acc.wait_for_everyone()
        self.assertEqual(read_rows(dest/"decisions.jsonl"), read_rows(dest/"rescore/decisions.jsonl"))
        self.assertTrue(math.isfinite(load_config(path/"best.json")["f1"]))


if __name__ == "__main__":
    # Optional distributed smoke test. Each rank uses the same temporary output directory.
    import os
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "--ddp":
        import torch.distributed as dist
        from accelerate.utils import DistributedDataParallelKwargs
        acc = Accelerator(cpu=True, kwargs_handlers=[DistributedDataParallelKwargs(
            find_unused_parameters=False, broadcast_buffers=False)])
        if acc.num_processes != 2 or int(os.environ["WORLD_SIZE"]) != 2:
            raise RuntimeError("Launch this smoke test with two worker processes")
        RLTests().tiny_run(Path(sys.argv[2]), acc)
        acc.wait_for_everyone()
        dist.destroy_process_group()
    else:
        unittest.main()
