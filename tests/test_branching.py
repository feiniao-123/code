from __future__ import annotations

import unittest

from memoryr2_v1.branching import (
    group_relative_advantages,
    rare_branch_adjustments,
    stable_signature,
)


class RareBranchRewardTests(unittest.TestCase):
    def _scores(self, rewards: list[tuple[int, str, float]]):
        return rare_branch_adjustments(
            [
                {"rank": rank, "outcome": outcome, "reward": reward}
                for rank, outcome, reward in rewards
            ],
            minimum_ranks=4,
            weight=0.1,
            value_scale=0.5,
        )

    def test_better_minority_branch_gets_bounded_positive_adjustment(self):
        scores = self._scores(
            [(rank, "common", 0.1) for rank in range(7)] + [(7, "rare", 0.8)]
        )

        self.assertGreater(scores[-1]["adjustment"], 0.0)
        self.assertEqual(scores[0]["adjustment"], 0.0)
        self.assertLessEqual(abs(scores[-1]["adjustment"]), 0.1)

    def test_worse_minority_branch_is_penalized(self):
        scores = self._scores(
            [(rank, "common", 0.8) for rank in range(7)] + [(7, "rare", 0.1)]
        )

        self.assertLess(scores[-1]["adjustment"], 0.0)

    def test_balanced_outcomes_do_not_receive_rarity_adjustment(self):
        scores = self._scores(
            [(rank, "left" if rank < 4 else "right", float(rank < 4)) for rank in range(8)]
        )

        self.assertTrue(all(score["adjustment"] == 0.0 for score in scores))

    def test_no_outcome_quality_difference_means_no_adjustment(self):
        scores = self._scores(
            [(rank, "common", 0.5) for rank in range(7)] + [(7, "rare", 0.5)]
        )

        self.assertTrue(all(abs(score["adjustment"]) < 1e-12 for score in scores))

    def test_rare_outcomes_compare_against_the_dominant_branch(self):
        scores = self._scores(
            [(rank, "common", 0.2) for rank in range(6)]
            + [(6, "rare-better", 0.4), (7, "rare-worse", 0.0)]
        )

        self.assertAlmostEqual(scores[6]["dominant_mean_reward"], 0.2)
        self.assertAlmostEqual(scores[7]["dominant_mean_reward"], 0.2)
        self.assertGreater(scores[6]["adjustment"], 0.0)
        self.assertLess(scores[7]["adjustment"], 0.0)

    def test_small_group_does_not_trigger_branch_reward(self):
        scores = self._scores(
            [(rank, "common", 0.1) for rank in range(2)] + [(2, "rare", 0.8)]
        )

        self.assertTrue(all(score["comparison_ranks"] == 0 for score in scores))

    def test_signatures_ignore_mapping_key_order(self):
        self.assertEqual(stable_signature({"a": 1, "b": 2}), stable_signature({"b": 2, "a": 1}))

    def test_writes_in_different_contexts_cannot_use_rank_advantage(self):
        entries = [
            {
                "group": "chunk",
                "role": "manager",
                "action_id": "chunk:manager:0",
                "rank": rank,
                "reward": 1.0 if rank == 0 else 0.0,
                "context": f"state-{rank}",
                "outcome": "same-operation",
                "cross_rank_advantage": False,
                "cross_rank_branch": False,
            }
            for rank in range(8)
        ]

        scores = group_relative_advantages(
            entries,
            minimum_branch_ranks=4,
            branch_weight=0.15,
            branch_value_scale=0.5,
            advantage_clip=2.0,
        )

        self.assertTrue(all(score["advantage"] == 0.0 for score in scores.values()))
        self.assertTrue(all(score["comparison_ranks"] == 0 for score in scores.values()))

    def test_branch_adjustment_changes_advantage_within_matching_context(self):
        entries = [
            {
                "group": "chunk",
                "role": "extractor",
                "action_id": "chunk:extractor",
                "rank": rank,
                "reward": 0.15 if rank == 7 else 0.1,
                "context": "same-input",
                "outcome": "rare" if rank == 7 else "common",
            }
            for rank in range(8)
        ]

        scores = group_relative_advantages(
            entries,
            minimum_branch_ranks=4,
            branch_weight=0.15,
            branch_value_scale=0.5,
            advantage_clip=2.0,
        )

        self.assertGreater(scores[("chunk:extractor", 7)]["adjustment"], 0.0)
        self.assertEqual(scores[("chunk:extractor", 7)]["comparison_ranks"], 8)
        self.assertGreater(scores[("chunk:extractor", 7)]["advantage"], 0.4375)

    def test_small_reward_differences_are_not_scaled_to_large_advantages(self):
        entries = [
            dict(group="chunk", role="matcher", action_id="match", rank=rank,
                 context="same", outcome="same", reward=0.01 * rank)
            for rank in range(2)
        ]
        scores = group_relative_advantages(
            entries, minimum_branch_ranks=4, branch_weight=0.15,
            branch_value_scale=0.5, advantage_clip=2.0,
        )
        self.assertAlmostEqual(scores[("match", 1)]["advantage"], 0.05)


if __name__ == "__main__":
    unittest.main()
