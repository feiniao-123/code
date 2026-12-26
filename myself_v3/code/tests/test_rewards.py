from __future__ import annotations

import unittest

from memoryr2_v1.rewards import (
    add_to_running_mean,
    citation_metrics,
    compare_evidence_claims,
    evidence_change_reward,
    uncited_evidence_ids,
)


class CitationRewardTests(unittest.TestCase):
    def test_invalid_citation_does_not_get_full_score_for_empty_gold(self):
        self.assertEqual(citation_metrics(["unknown"], ["m1"], set(), {})["citation_f1"], 0)
        self.assertEqual(citation_metrics([], ["m1"], set(), {})["citation_f1"], 1)

    def test_write_losing_three_sources_and_gaining_one_has_negative_reward(self):
        self.assertAlmostEqual(evidence_change_reward({"new"}, {"old1", "old2", "old3"}, 0.3), -0.6)

    def test_lost_claim_counts_even_when_source_still_exists(self):
        before = {"d1:1": {"owns two cats", "owns three dogs"}, "d1:2": {"works downtown"}}
        after = {"d1:1": {"owns three dogs"}, "d1:2": {"works downtown"}, "d2:1": {"got a new job"}}
        self.assertEqual(compare_evidence_claims(before, after), ({"d2:1"}, {"d1:1"}))

    def test_zero_score_questions_are_included_in_component_mean(self):
        values = {}
        counts = {}
        total_change = 0.0
        total_change += add_to_running_mean(values, counts, "qa_answer", 1.0)
        total_change += add_to_running_mean(values, counts, "qa_answer", 0.0)
        total_change += add_to_running_mean(values, counts, "qa_answer", 0.0)

        self.assertAlmostEqual(values["qa_answer"], 1.0 / 3.0)
        self.assertEqual(counts["qa_answer"], 3)
        self.assertAlmostEqual(total_change, 1.0 / 3.0)

    def test_only_retrieved_expected_evidence_is_counted_as_uncited(self):
        self.assertEqual(
            uncited_evidence_ids(
                {"retrieved-and-cited", "retrieved-but-uncited", "unrelated"},
                {"retrieved-and-cited"},
                {"retrieved-and-cited", "retrieved-but-uncited", "not-retrieved"},
            ),
            {"retrieved-but-uncited"},
        )


if __name__ == "__main__":
    unittest.main()
