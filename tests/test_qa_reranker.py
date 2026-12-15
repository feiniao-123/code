import unittest

from memoryr2_v1.qa_reranker import (
    apply_reranker, pack_reranker_prompt, qa_reranker_candidates, supervised_selection, supporting_details,
)


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return list(messages[0]["content"].encode())


def record(memory_id, text, *sources):
    return {
        "memory_id": memory_id,
        "fact_text": text,
        "sources": [{"dia_id": source} for source in sources],
    }


class RerankerTests(unittest.TestCase):
    def test_candidate_supplement_preserves_hybrid_top_k_and_adds_dated_entity(self):
        ranked = [record(str(index), "Unrelated.", "d1:1") for index in range(36)]
        ranked[-1]["fact_text"] = "Audrey started that job in 2024."
        memory = type("Memory", (), {"answer_context": lambda self, *args, **kwargs: ranked})()
        supplemented = qa_reranker_candidates(memory, "What did Audrey start in 2024?", 10, "hybrid_with_entity_time")
        self.assertEqual(supplemented[:10], ranked[:10])
        self.assertIn(ranked[-1], supplemented[:30])
        self.assertEqual(len({item["memory_id"] for item in supplemented}), len(ranked))

    def setUp(self):
        self.ranked = [
            record("a", "A different event.", "d1:1"),
            record("b", "A detail in the first session.", "d1:2"),
            record("c", "A repetition.", "d1:2"),
            record("d", "A complementary detail.", "d2:2"),
        ]

    def test_labels_prefer_new_evidence(self):
        target = supervised_selection([set(), {("d1:2", "one")}, {("d1:2", "one")}, {("d2:2", "two")}], 3)
        self.assertEqual(target, {"selected_memory_ids": [2, 4]})
        self.assertEqual(supervised_selection([], 3), {"selected_memory_ids": []})

    def test_gold_source_without_answer_is_uncertain(self):
        question = "What organization did Audrey donate to?"
        generic = record("a", "Audrey donated to an organization she cares about.", "d1:1")
        specific = record("b", "Audrey donated to the animal shelter.", "d1:1")
        self.assertFalse(supporting_details(question, "Animal shelter", ["d1:1"], generic))
        self.assertEqual(
            supporting_details(question, "Animal shelter", ["d1:1"], specific),
            {("d1:1", "animal"), ("d1:1", "shelter")},
        )
        self.assertFalse(supporting_details(question, "Animal shelter", ["d1:2"], specific))

    def test_distinct_details_from_one_source_remain_selectable(self):
        coverages = [{("d1:1", "apple")}, {("d1:1", "apple")}, {("d1:1", "pear")}]
        self.assertEqual(supervised_selection(coverages, 3), {"selected_memory_ids": [1, 3]})

    def test_packing_skips_oversized_candidate_and_renumbers(self):
        ranked = [record("oversized", "x" * 5000), *self.ranked]
        _, packed = pack_reranker_prompt(Tokenizer(), "Which event?", ranked, 1200, 2)
        self.assertEqual(packed, self.ranked)
        ordered, log = apply_reranker(
            Tokenizer(), "Which event?", ranked, 1200, 2, lambda _: '{"selected_memory_ids":[4,2]}',
        )
        self.assertEqual(log["reranker_candidate_ids"], ["a", "b", "c", "d"])
        self.assertEqual([item["memory_id"] for item in ordered], ["d", "b", "oversized", "a", "c"])

    def test_invalid_or_empty_selection_falls_back_to_hybrid(self):
        for response in ('{"selected_memory_ids":[1,1]}', '{"selected_memory_ids":[9]}',
                         '{"selected_memory_ids":[true]}', '{"wrapper":{"selected_memory_ids":[1]}}',
                         '{"selected_memory_ids":[]}'):
            with self.subTest(response=response):
                ordered, log = apply_reranker(Tokenizer(), "Question?", self.ranked, 1200, 2, lambda _: response)
                self.assertEqual(ordered, self.ranked)
                self.assertEqual(log["reranker_valid_selection"], response.endswith(":[]}"))
