import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from transformers import Qwen2Config, Qwen2ForCausalLM

from memoryr2_v1.future_value import make_probe, training_idf, terms
from train import merge_config, load_config
from memoryr2_v1.shared_lora import JointQwen, ROLES
from memoryr2_v1.joint_read import read_question, training_questions
from memoryr2_v1.policy import ActionRecord, MultiRolePolicy
from memoryr2_v1.trainer import MemoryRLTrainer


class JointTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        config = Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                             max_position_embeddings=64, tie_word_embeddings=True,
                             bos_token_id=1, eos_token_id=2, pad_token_id=0, use_cache=False)
        self.base = Qwen2ForCausalLM(config).eval()
        self.spec = dict(source_rank=2, private_rank=1, shared_rank=4, targets=["q_proj", "v_proj"],
                         logit_block=2, scale=2.0)
        self.ids = torch.tensor([[1, 4, 5, 6, 7, 8]])
        self.batch = dict(input_ids=self.ids, attention_mask=torch.ones_like(self.ids), target_ids=self.ids[0, -4:])

    def test_independent_rank8_isolation(self):
        model = JointQwen(self.base, dict(self.spec, source_rank=8, private_rank=8, shared_rank=0))
        self.assertEqual(model.budget["shared"], 0)
        self.assertEqual(model.budget["deployed"], model.budget["original"])
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.01)
        for role in ROLES:
            model.set_adapter(role)
            opt.zero_grad(set_to_none=True)
            before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
            (-model(**self.batch).mean()).backward()
            opt.step()
            changed = [n for n, p in model.named_parameters() if n in before and not torch.equal(p, before[n])]
            self.assertTrue(changed)
            self.assertTrue(all(f".private.{role}." in n for n in changed))

    def test_each_role_updates_shared_and_own_parameters_and_reloads(self):
        base = copy.deepcopy(self.base)
        with torch.no_grad():
            expected = base(self.ids).logits[0, -5:-1].log_softmax(-1).gather(1, self.ids[0, -4:, None])[:, 0]
        self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model = JointQwen(self.base, self.spec).train()
        self.assertEqual(model.budget["original"], model.budget["deployed"])
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.01)
        for role in ROLES:
            model.set_adapter(role)
            optimizer.zero_grad(set_to_none=True)
            scores = model(**self.batch)
            if role == ROLES[0]:
                torch.testing.assert_close(scores, expected)
            (-scores.mean()).backward()
            live = [key for key, param in model.named_parameters() if param.grad is not None and param.grad.abs().sum()]
            self.assertTrue(any(".shared." in key for key in live))
            self.assertTrue(any(f".private.{role}." in key for key in live))
            self.assertTrue(all(".shared." in key or f".private.{role}." in key for key in live))
            optimizer.step()
        model.eval()
        with model.disable_adapter(), torch.no_grad():
            torch.testing.assert_close(model(**self.batch), expected)
        self.assertEqual(model.role, ROLES[-1])
        with TemporaryDirectory() as directory, torch.no_grad():
            model.save_joint(directory)
            restored = JointQwen.load_joint(base, Path(directory)).eval()
            for role in ROLES:
                restored.set_adapter(role)
                model.set_adapter(role)
                torch.testing.assert_close(restored(**self.batch), model(**self.batch))
                restored.set_reference_mode(True)
                torch.testing.assert_close(restored(**self.batch), model(**self.batch))
                restored.set_reference_mode(False)
            self.assertEqual(restored.generate(input_ids=self.ids, max_new_tokens=1).shape[-1], 7)

    def test_rejects_excess_parameters(self):
        with self.assertRaises(ValueError):
            JointQwen(self.base, dict(self.spec, shared_rank=5))

    def test_peft_import_reconstruction_and_compression(self):
        with TemporaryDirectory() as directory:
            config = {"joint_memory": self.spec}
            for role in ROLES:
                folder = Path(directory) / role
                folder.mkdir()
                config[role + "_sft"] = str(folder)
                (folder / "adapter_config.json").write_text(json.dumps(dict(
                    r=2, lora_alpha=4, peft_type="LORA", target_modules=self.spec["targets"], bias="none",
                )))
                state = {}
                for target in self.spec["targets"]:
                    key = "base_model.model.model.layers.0.self_attn." + target + ".lora_"
                    state[key + "A.weight"] = torch.eye(2, 16)
                    b = torch.eye(16, 2)
                    b[0, 0] = 2
                    state[key + "B.weight"] = b
                save_file(state, str(folder / "adapter_model.safetensors"))
            full = JointQwen.from_roles(copy.deepcopy(self.base), {**config, "joint_memory": dict(
                self.spec, shared_rank=0, private_rank=2)})
            small = JointQwen.from_roles(self.base, config)
            for model, diag in [(full, [4, 2]), (small, [4, 0])]:
                layer = next(iter(model.layers.values()))
                x = torch.eye(16)
                torch.testing.assert_close((layer(x) - layer.base(x)).diag()[:2], torch.tensor(diag).float())
            self.assertAlmostEqual(small.budget["mean_discarded_energy_fraction"]["matcher"], 0.2, places=5)

    def test_sft_reference_stays_available_after_private_update(self):
        with TemporaryDirectory() as directory:
            config = {"joint_memory": self.spec}
            for role in ROLES:
                folder = Path(directory) / role
                folder.mkdir()
                config[role + "_sft"] = str(folder)
                (folder / "adapter_config.json").write_text(json.dumps(dict(
                    r=2, lora_alpha=4, peft_type="LORA", target_modules=self.spec["targets"], bias="none",
                )))
                state = {}
                for target in self.spec["targets"]:
                    key = "base_model.model.model.layers.0.self_attn." + target + ".lora_"
                    state[key + "A.weight"] = torch.eye(2, 16)
                    state[key + "B.weight"] = torch.eye(16, 2)
                save_file(state, str(folder / "adapter_model.safetensors"))
            model = JointQwen.from_roles(copy.deepcopy(self.base), config).eval()
            model.set_adapter("manager")
            with torch.no_grad():
                reference = model(**self.batch)
            model.train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
            loss = -model(**self.batch).mean()
            loss.backward()
            optimizer.step()
            model.eval()
            model.set_reference_mode(True)
            with torch.no_grad():
                restored = model(**self.batch)
            model.set_reference_mode(False)
            torch.testing.assert_close(restored, reference)


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return list(messages[0]["content"].encode())

    def encode(self, text, **kwargs):
        return list(text.encode())

    def __call__(self, text, **kwargs):
        return dict(input_ids=list(text.encode()), offset_mapping=[(i, i+1) for i in range(len(text))])


class CreditTests(unittest.TestCase):
    def setUp(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        base = load_config(configs / "train.json")
        base["local_branch_replay"].pop("lookahead_chunks", None)
        merged = merge_config(base, load_config(configs / "joint_2080.json"))
        self.t = t = MemoryRLTrainer.__new__(MemoryRLTrainer)
        t.config = merged
        t.exploration_anneal_epochs = merged["exploration"]["anneal_epochs"]
        t.exploration_temperature_start = merged["exploration"]["temperature_start"]
        t.exploration_temperature_end = merged["exploration"]["temperature_end"]
        t.joint = merged["joint_memory"]
        t.local_branch = merged["local_branch_replay"]
        t.weights = merged["reward_weights"]
        t.qa_answer_format = "compact"
        t.qa_top_k = 1
        t.accelerator = SimpleNamespace(process_index=0, num_processes=1)
        records = [dict(memory_id=mid, fact_text=mid, sources=[dict(dia_id=dia)],
                        source_actions={dia: ["manager", "matcher", "extractor"]})
                   for mid, dia in [("good", "d1:1"), ("bad", "d2:1")]]
        self.bank = SimpleNamespace(sample_id="s", records={r["memory_id"]: r for r in records},
                                    answer_context=lambda *a, **k: records, mark_citations=lambda *_: None)
        self.q = dict(question="Dog name?", answer="Pepper", category=1, qa_sign=3,
                      has_complete_evidence=True, evidence_ids=["d1:1"])

    def score(self, answer, citations):
        return self.t._score_question(self.q, self.bank, [self.bank.records["good"]],
                                      json.dumps(dict(answer=answer, citations=citations)), mark=False)

    def test_candidate_updates_and_forced_baseline(self):
        moves = []
        self.t.policy = SimpleNamespace(update_action=lambda role, rec, adv: moves.append((role, adv)))
        matcher = ActionRecord("m", "m", "matcher", [1], [2], [0.])
        forced = ActionRecord("f", "f", "manager", [1], [2], [0.],
                              metadata=dict(requested_operation="ADD", branch_replay=True,
                                            local_branch_advantage=1.0))
        fact = dict(fact_text="John plays basketball daily.")
        self.t._candidate_feedback(matcher, fact, [dict(fact, memory_id="a")], ["a"])
        self.t.update_group([matcher, forced])
        self.assertEqual(moves, [("matcher", 0.08)])

    def test_legacy_config_keeps_replay_and_answer_priority(self):
        self.assertEqual(self.t.local_branch["lookahead_chunks"], 2)
        self.assertEqual(self.t.local_branch["anchors_per_conversation"], 4)
        right = self.score("Pepper", [])
        wrong = self.score("wrong", ["good"])
        self.assertGreater(right["total"], wrong["total"])
        self.q["evidence_ids"].append("d2:1")
        self.assertEqual(self.score("Pepper", [])["cross_session_reward"], 0)
        full = self.t._score_question(self.q, self.bank, list(self.bank.records.values()),
                                      '{"answer":"Pepper","citations":[]}', mark=False)
        self.assertGreater(full["cross_session_reward"], 0)

    def test_qa_changes_actual_writer_updates_only_on_live_lineage(self):
        def updates(answer):
            actions = [ActionRecord(role, "g", role, [1], [2], [0.0],
                                    metadata={"local_branch_advantage": 0.5}) for role in ROLES[:3]]
            actions.append(ActionRecord("manager:replay", "g", "manager", [1], [2], [0.0],
                                        metadata={"branch_replay": True, "local_branch_advantage": 0.5}))
            values = {}
            self.t.policy = SimpleNamespace(update_action=lambda role, r, a, **kwargs: values.update({r.action_id: a}))
            self.t._assign_question_reward(self.score(answer, []), actions)
            self.t.update_group(actions)
            return values
        right, wrong = updates("Pepper"), updates("wrong")
        for role in ["manager", "matcher"]:
            self.assertGreater(right[role], wrong[role])
        self.assertEqual(right["manager:replay"], wrong["manager:replay"])

    def test_invalid_read_cannot_profit_from_correct_fallback(self):
        replies = iter(["invalid", '{"selected_memory_ids":[2]}'])
        answers = iter(['{"answer":"Pepper","citations":["good"]}', '{"answer":"wrong","citations":[]}'])
        def sample(role, ids, aid, group, metadata, stochastic):
            metadata["completion_text"] = next(replies)
            return ActionRecord(aid, group, role, ids, [1], [0.0], metadata=metadata)
        self.t.policy = SimpleNamespace(tokenizer=Tokenizer(), sample=sample, answer_ids_batch=lambda _: [next(answers)])
        self.t.read_train_ids = {3}
        actions = []
        result = read_question(self.t, self.q, self.bank, actions, 1., 5, False)
        self.assertEqual(result["answer_f1"], 1)
        self.assertLess(actions[0].reward, 0)
        self.assertLess(actions[0].metadata["local_branch_advantage"], 0)
        self.assertNotIn("read_answer", actions[0].metadata["reward_components"])

    def test_sampler_mixes_strata_without_losing_coverage(self):
        questions = [dict(self.q, qa_sign=i, category=1 if i < 20 else 4,
                          evidence_ids=["d1:1", "d2:1"] if i < 20 else ["d1:1"]) for i in range(60)]
        groups = [training_questions(questions, epoch, 12) for epoch in range(1, 6)]
        for group in groups:
            self.assertEqual(sum(i < 20 for i in group), 4)
        self.assertEqual(len(set.union(*groups)), 60)
        self.assertEqual(groups[0], training_questions(questions[::-1], 1, 12))

    def test_train_only_word_weights_and_filler_filter(self):
        self.assertFalse(terms("It's amazing, that's awesome, cool!"))
        rows = [dict(turns=[dict(text=text, split="train")]) for text in ["Pepper arrived", "Toby arrived"]]
        weights = training_idf([dict(chunks=rows)])
        self.assertGreater(weights["pepper"], weights["arrived"])
        rows[1]["turns"][0]["split"] = "test"
        with self.assertRaises(ValueError):
            training_idf([dict(chunks=rows)])

    def test_gradient_monitor_does_not_change_gradients(self):
        p = MultiRolePolicy.__new__(MultiRolePolicy)
        p.accelerator = SimpleNamespace(is_main_process=True)
        param = torch.nn.Parameter(torch.ones(128))
        p.shared_params = [param]
        p.grad_interval = 1
        p.grad_steps, p.grad_samples, p.grad_previous, p.grad_cosines = {}, {}, {}, {}
        for role, sign in [("matcher", 1), ("manager", -1)]:
            param.grad = torch.ones_like(param) * sign
            p._sample_shared_gradients(role)
            self.assertTrue(torch.all(param.grad == sign))
        result = p.gradient_summary()
        self.assertAlmostEqual(result["sampled_cosine"]["manager/matcher"], -1, places=5)
        self.assertEqual(p.gradient_summary()["sample_count"], {})


class TrajectoryTests(unittest.TestCase):
    def test_future_targets_cannot_enter_prompt_or_modify_bank(self):
        def score(prompt, targets, mask):
            self.assertNotIn(b"tomorrow", bytes(prompt))
            self.assertIn(b"tomorrow", bytes(targets))
            self.assertEqual(bytes(t for t, keep in zip(targets, mask) if keep), b"Pepper")
            return float(b"Pepper" in bytes(prompt))
        policy = SimpleNamespace(tokenizer=Tokenizer(), future_logprob=score)
        now = dict(chunk_sign=1, turns=[dict(text="I have a dog named Pepper.", split="train")])
        later = dict(chunk_sign=2, turns=[dict(text="Pepper visits tomorrow", split="train")])
        cfg = dict(weight=0.1, target_tokens=32, prompt_tokens=128)
        probe = make_probe(policy, now, [later], cfg)
        bank = SimpleNamespace(records={})
        before = probe.score(bank)
        bank.records["m"] = dict(fact_text="Pepper", memory_id="m")
        original = copy.deepcopy(bank.records)
        self.assertGreater(probe.gain(bank, before), 0)
        self.assertEqual(bank.records, original)
        with self.assertRaises(ValueError):
            make_probe(policy, now, [now], cfg)
        later["turns"][0]["split"] = "val"
        with self.assertRaises(ValueError):
            make_probe(policy, now, [later], cfg)

    def test_eight_rank_schedule_with_missing_actions_and_local_branches(self):
        scores = []
        for rank in range(8):
            row = {}
            for role in ROLES:
                if role == "qa_reranker" and rank != 3:
                    continue
                row[role] = dict(role=role, group=role, reward=float(rank), context="c", outcome="o",
                                 local_advantage=0 if role == "extractor" else 0.5, replay=False)
            scores.append(row)
        schedules = []
        def gather(target, values):
            target[:] = scores
        for rank, actions in enumerate(scores):
            trainer = MemoryRLTrainer.__new__(MemoryRLTrainer)
            trainer.accelerator = SimpleNamespace(process_index=rank, num_processes=8)
            trainer.weights = {}
            trainer.local_branch = {}
            schedule = []
            trainer.policy = SimpleNamespace(update_action=lambda role, rec, adv: schedule.append((role, adv)))
            records = [ActionRecord(name, name, name, [1], [2], [0.0]) for name in actions]
            with patch("memoryr2_v1.trainer.dist.all_gather_object", gather):
                trainer.update_group(records)
            schedules.append(schedule)
        for rank, schedule in enumerate(schedules):
            self.assertEqual([role for role, _ in schedule], sorted(ROLES))
            self.assertEqual(dict(schedule)["qa_reranker"], 0.5 if rank == 3 else 0)
            self.assertNotEqual(dict(schedule)["extractor"], 0)

    def test_only_primary_read_changes_memory_and_writer_rewards(self):
        candidates = [dict(memory_id=f"m{i}", fact_text="dog", sources=[dict(dia_id=f"d1:{i}")])
                      for i in [1, 2]]
        citations, credited = [], []
        memory = SimpleNamespace(sample_id="s", answer_context=lambda *a, **k: candidates,
                                 mark_citations=citations.extend)
        sequence = iter([1, 2])
        def sample(role, ids, aid, group, metadata, stochastic):
            metadata["completion_text"] = json.dumps({"selected_memory_ids": [next(sequence)]})
            return ActionRecord(aid, group, role, ids, [1], [0.0], metadata=metadata)
        def score(question, memory, visible, response, mark):
            self.assertFalse(mark)
            mid = visible[0]["memory_id"]
            return dict(answer_reward=float(mid == "m2"), retrieval_reward=0, citation_reward=0,
                        retrieved_memory_ids=[mid], citations=[mid])
        trainer = SimpleNamespace(
            config=dict(joint_memory=dict(read_samples=2), max_prompt_tokens=3072), read_train_ids={42},
            weights={}, qa_top_k=1, qa_answer_format="legacy",
            policy=SimpleNamespace(tokenizer=Tokenizer(), sample=sample, answer_ids_batch=lambda ids: ["answer"]),
            _score_question=score, _assign_question_reward=lambda row, *a: credited.append(row),
            exploration_temperature=lambda epoch: 1.0,
            _add_reward=MemoryRLTrainer._add_reward,
        )
        records = []
        read_question(trainer, dict(question="Who?", qa_sign=42), memory, records, 1, 5, False)
        self.assertEqual(citations, ["m1"])
        self.assertEqual(len(credited), 1)
        self.assertEqual(len(records), 2)
        self.assertTrue(records[1].metadata["branch_replay"])
        self.assertGreater(records[1].metadata["local_branch_advantage"], 0)
        self.assertLess(records[0].metadata["local_branch_advantage"], 0)
