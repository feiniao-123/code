import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluate_qa_reranker_checkpoints import best_answer_checkpoint, completed_adapters

from memoryr2_v1.qa_reranker_rl import (
    answer_order_deltas, answer_replacement_deltas, covered_details, has_retrieval_signal, is_hard_state,
    ranking_outcome, rare_branch_rewards, relative_advantages, replacement_actions, score_ranking,
)


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return list(messages[0]["content"].encode())


def record(memory_id, source, **fields):
    return {"memory_id": memory_id, "fact_text": memory_id, "sources": [{"dia_id": source}], **fields}


class RerankerRewardTests(unittest.TestCase):
    def setUp(self):
        ranked = [
            record("relevant", "d1:1"),
            record("distractor", "d1:5"),
            record("complement", "d2:1", supporting_details=[["d2:1", "apples"]]),
        ]
        self.item = {
            "question": "Which items were bought?",
            "ranked": ranked,
            "candidates": ranked,
            "expected": {"d1:1", "d2:1"},
            "hybrid_visible": ranked[:2],
            "candidate_details": {"apples"},
            "cross_session": True,
        }
        self.item["sft_reference"] = ranking_outcome(
            Tokenizer(), self.item, '{"selected_memory_ids":[]}', 2000, 2,
        )

    def score(self, response):
        return score_ranking(Tokenizer(), self.item, response, 2000, 2)

    def test_baseline_fallback(self):
        empty = self.score('{"selected_memory_ids":[]}')
        invalid = self.score('{"selected_memory_ids":[9]}')
        self.assertEqual(empty["reward"], 0)
        self.assertEqual(invalid["recall"], empty["recall"])
        self.assertLess(invalid["reward"], empty["reward"])
        self.assertFalse(has_retrieval_signal([empty, invalid]))
        self.assertTrue(has_retrieval_signal([empty, self.score('{"selected_memory_ids":[3]}')]))

    def test_complementary_evidence_and_detail(self):
        score = self.score('{"selected_memory_ids":[3]}')
        self.assertEqual(score["gained"], 1)
        self.assertEqual(score["lost"], 0)
        self.assertEqual(score["detail_delta"], 1)
        self.assertTrue(score["full"])
        self.assertAlmostEqual(score["reward"], 1.1)

    def test_replacing_correct_evidence_with_a_distractor_loses_reward(self):
        score = self.score('{"selected_memory_ids":[3,2]}')
        self.assertEqual(score["gained"], 1)
        self.assertEqual(score["lost"], 1)
        self.assertFalse(score["full"])
        self.assertLess(score["reward"], self.score('{"selected_memory_ids":[3]}')["reward"])
        self.assertEqual(score["recall"], 0.5)

    def test_budget_skips_selected_evidence_that_does_not_fit(self):
        self.item["candidates"][2]["fact_text"] = "very long " * 2000
        score = self.score('{"selected_memory_ids":[3]}')
        self.assertEqual(score["gained"], 0)
        self.assertEqual(score["reward"], 0)

    def test_relative_advantages(self):
        self.assertEqual(relative_advantages([3.0, 3.0, 3.0]), [0.0, 0.0, 0.0])
        small = relative_advantages([-0.05, 0.05])
        self.assertEqual(small, [-0.5, 0.5])

    def test_sft_details_are_protected_even_if_source_recall_is_unchanged(self):
        records = self.item["ranked"]
        self.item["ranked"] = self.item["candidates"] = [
            *records, record("generic", "d2:1"),
        ]
        sft = '{"selected_memory_ids":[3]}'
        self.item["sft_reference"] = ranking_outcome(Tokenizer(), self.item, sft, 2000, 2)
        self.assertEqual(self.score(sft)["reward"], 0)
        replaced = self.score('{"selected_memory_ids":[4]}')
        self.assertEqual(replaced["recall"], 1)
        self.assertEqual(replaced["lost"], 0)
        self.assertEqual(replaced["details_lost"], 1)
        self.assertLess(replaced["reward"], 0)
        self.assertLess(self.score('{"selected_memory_ids":[]}')["reward"], 0)

    def test_rare_bonus_requires_new_evidence_without_losses(self):
        baseline = self.score('{"selected_memory_ids":[]}')
        better = self.score('{"selected_memory_ids":[3]}')
        loses = self.score('{"selected_memory_ids":[3,2]}')
        scores = [baseline, baseline, better, loses]
        rewards = rare_branch_rewards(scores)
        self.assertGreater(rewards[2], better["reward"])
        self.assertEqual(rewards[3], loses["reward"])
        self.assertEqual(rare_branch_rewards([baseline, better]), [0, better["reward"]])

    def test_hard_sampling_requires_an_available_missing_source_or_detail(self):
        self.assertTrue(is_hard_state(self.item, 2))
        self.item["sft_reference"] = ranking_outcome(
            Tokenizer(), self.item, '{"selected_memory_ids":[3]}', 2000, 2,
        )
        self.assertFalse(is_hard_state(self.item, 2))

    def test_detail_from_two_sources_counts_once(self):
        self.item["ranked"][0]["supporting_details"] = [["d1:1", "apples"]]
        self.item["candidate_details"] = covered_details(self.item["ranked"])
        reference = self.score('{"selected_memory_ids":[3]}')
        self.item["sft_reference"] = reference
        score = self.score('{"selected_memory_ids":[3,2]}')
        self.assertEqual(self.item["candidate_details"], {"apples"})
        self.assertEqual(score["lost"], 1)
        self.assertEqual(score["details_lost"], 0)

    def test_order_reward_ignores_duplicates_invalid_outputs_and_different_sets(self):
        self.item["reference_answer"] = "Apples"
        scores = [self.score(json.dumps({"selected_memory_ids": positions})) for positions in (
            [1, 2], [2, 1], [1, 2], [3, 2], [9],
        )]
        seen = []

        def answer_batch(prompts):
            seen.extend(prompts)
            return ['{"answer":"apples","citations":[]}', '{"answer":"bananas","citations":[]}']

        self.assertEqual(answer_order_deltas(Tokenizer(), self.item, scores, answer_batch, 1), ([0] * 5, 0))
        self.assertEqual(seen, [])
        self.assertEqual(answer_order_deltas(Tokenizer(), self.item, scores, answer_batch, 2),
                         ([0.5, -0.5, 0.5, 0, 0], 2))
        self.assertEqual(len(seen), 2)
        self.assertNotEqual(*seen)
        self.item["reference_answer"] = " "
        self.assertEqual(answer_order_deltas(Tokenizer(), self.item, scores, answer_batch, 2), ([0] * 5, 0))
        self.assertEqual(len(seen), 2)

    def test_preference_swaps_exactly_one_visible_slot(self):
        actions = list(replacement_actions(Tokenizer(), self.item, 2000, 2))
        _, _, first, second, outgoing, incoming, priority = actions[0]
        self.assertEqual(first["visible_ids"], ["relevant", "distractor"])
        self.assertEqual(second["visible_ids"], ["relevant", "complement"])
        self.assertEqual((outgoing, incoming, priority), ("distractor", "complement", (1, 1, 1)))

    def test_answer_replacement_rewards_only_actually_scored_valid_actions(self):
        self.item["reference_answer"] = "Apples"
        scores = [self.score(json.dumps({"selected_memory_ids": positions}))
                  for positions in ([1, 2], [1, 3], [3, 1], [9])]
        answers = lambda prompts: ['{"answer":"pears","citations":[]}', '{"answer":"apples","citations":[]}']
        self.assertEqual(answer_replacement_deltas(Tokenizer(), self.item, scores, answers, 1), ([0] * 4, 0, False))
        self.assertEqual(answer_replacement_deltas(Tokenizer(), self.item, scores, answers, 2),
                         ([-0.5, 0.5, 0, 0], 2, True))
        malformed = lambda prompts: ['{"answer":', '{"answer":"apples","citations":[]}']
        self.assertEqual(answer_replacement_deltas(Tokenizer(), self.item, scores, malformed, 2), ([0] * 4, 2, False))


class AnswerCheckpointTests(unittest.TestCase):
    def test_only_logged_checkpoints_are_compared_and_ties_keep_earlier_weights(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            sft, epoch_one = directory / "sft", directory / "checkpoint-0001"
            (directory / "metrics.jsonl").write_text(chr(10).join(
                json.dumps({"epoch": epoch}) for epoch in (0, 1)
            ), encoding="utf-8")
            for adapter in (sft, epoch_one, directory / "checkpoint-0002"):
                adapter.mkdir()
                (adapter / "adapter_config.json").touch()
                (adapter / "adapter_model.safetensors").touch()
            self.assertEqual(completed_adapters(directory, sft), [(0, sft), (1, epoch_one)])
            (epoch_one / "adapter_model.safetensors").unlink()
            with self.assertRaises(ValueError):
                completed_adapters(directory, sft)
        self.assertEqual(best_answer_checkpoint([
            {"epoch": 0, "answer_f1": 0.2, "citation_f1": 0.1},
            {"epoch": 1, "answer_f1": 0.2, "citation_f1": 0.9},
            {"epoch": 2, "answer_f1": 0.1, "citation_f1": 0.9},
        ])["epoch"], 0)
