import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluate import Evaluator, save_evaluation
from memoryr2_v1.memory import MemoryBank
from memoryr2_v1.retention import MODES, RetentionStudy, audit_sources, coverage, source_ids, stored_details


def turn(key, text, speaker="Sam"):
    return dict(dia_id=key, text=text, speaker=speaker)


def fact(key="d1:1"):
    return dict(dia_id=key, fact_text="Sam owns dogs.", session_id=1, session_time="March",
                fact=dict(subject="Sam", predicate="owns", object="dogs", attributive=0, adverbial=0, complement=0))


class Vector:
    def __matmul__(self, other):
        return .5


class Encoder:
    def cached(self, text):
        return Vector()

    def cosine(self, quote, body):
        return .9 if "dogs" in quote else .1


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return list(messages[0]["content"].encode())

    def encode(self, text, **kwargs):
        return list(text)


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.bank = MemoryBank("test", 5, Encoder(), len, 200)
        self.mid = self.bank.apply(dict(operation="ADD"), fact(), set(), 1, "a")["affected_memory_id"]
        self.turns = [turn("d1:1", "Sam owns dogs."), turn("d1:2", "We adopted Pepper on June 9.")]

    def test_independent_real_source_and_no_core_mutation(self):
        before = self.bank.export_state(True)
        study = RetentionStudy(MODES)
        study.observe(self.bank, self.turns, 1, "March")
        view = study.view(self.bank, "residual")
        self.assertEqual(source_ids(view.records.values()), {"d1:1", "d1:2"})
        q = view.records["test-qd1-2"]
        self.assertEqual(q["fact_text"], "Sam: We adopted Pepper on June 9.")
        self.assertEqual(q["sources"], [dict(dia_id="d1:2", session_id=1, session_time="March")])
        self.assertEqual(view.tokens_used, sum(len(r["fact_text"]) for r in view.records.values()))
        self.assertEqual(before, self.bank.export_state(True))
        self.assertNotIn("oracle", study.pools)
        self.assertEqual(study.pools["similarity"][0].dia_id, "d1:1")
        with self.assertRaises(ValueError):
            study.view(self.bank, "oracle")

    def test_same_source_detail_and_removal(self):
        study = RetentionStudy(["residual", "random", "similarity"], 1.)
        turns = [turn("d1:1", "I own three dogs named Pepper, Panda and Toby.")]
        study.observe(self.bank, turns, 1, "March")
        qs = [dict(answer="three", category=1, evidence_ids=["d1:1"])]
        chunks = [dict(turns=turns)]
        view = study.view(self.bank, "residual")
        self.assertGreater(stored_details(chunks, qs, view)["detail_hits"],
                           stored_details(chunks, qs, self.bank)["detail_hits"])
        self.bank.apply(dict(operation="DELETE", memory_id=self.mid), fact(), {self.mid}, 2, "d")
        study.observe(self.bank, [], 2, "May")
        for mode in study.modes:
            self.assertFalse(study.view(self.bank, mode).records)

    def test_core_reclaims_space_and_evicted_quotes_do_not_return(self):
        study = RetentionStudy(["residual", "random"], 1.)
        study.observe(self.bank, self.turns, 1, "March")
        big = dict(fact("d2:1"), fact_text="x" * (200 - self.bank.tokens_used), session_id=2)
        mid = self.bank.apply(dict(operation="ADD"), big, set(), 2, "b")["affected_memory_id"]
        study.observe(self.bank, [], 2, "April")
        self.assertEqual(self.bank.tokens_used, 200)
        self.bank.apply(dict(operation="DELETE", memory_id=mid), big, {mid}, 3, "c")
        study.observe(self.bank, [], 3, "May")
        for mode in study.modes:
            self.assertEqual(study.view(self.bank, mode).tokens_used, self.bank.tokens_used)

    def test_zero_fraction_and_raw_fifo(self):
        study = RetentionStudy(["raw", "residual", "random", "similarity"], 0.)
        self.bank.budget = 40
        study.observe(self.bank, self.turns, 1, "March")
        self.assertEqual(source_ids(study.view(self.bank, "raw").records.values()), {"d1:2"})
        for mode in ("residual", "random", "similarity"):
            self.assertEqual(study.view(self.bank, mode).records, self.bank.records)
        with self.assertRaises(ValueError):
            RetentionStudy(["core"], 1.1)
        with self.assertRaises(ValueError):
            study.observe(MemoryBank("test", 5, None, len, 500, {"fraction": .25}), [], 1, "")

    def test_no_label_or_future_access_and_repeatable_random(self):
        outputs = []
        for label in ("d1:1", "d1:2"):
            study = RetentionStudy(["random", "residual"], .18, 71)
            turns = [dict(t, answer=label, expected_evidence=[label]) for t in self.turns]
            study.observe(self.bank, turns, 1, "March")
            outputs.append(study.pools)
        self.assertEqual(*outputs)
        self.assertTrue(outputs[0]["random"])

    def test_suggest_only_same_speaker(self):
        turns = [turn("d24:2", "I recently adopted another pup from a shelter."),
                 turn("d24:4", "He is doing great at home.")]
        facts = [dict(dia_id="d24:4", fact_text="Sam recently adopted a puppy from a shelter.")]
        self.assertEqual(list(audit_sources(turns, facts))[0]["suggested"], "d24:2")
        self.assertEqual(facts[0]["dia_id"], "d24:4")
        turns[0]["speaker"] = "Max"
        self.assertEqual(list(audit_sources(turns, facts)), [])

    def test_pair_weighted_missing_and_category_filter(self):
        qs = [dict(category=1, evidence_ids=["d1:1", "d2:1"], answer="ok"),
              dict(category=2, evidence_ids=["d1:1"], answer="ok"),
              dict(category=5, evidence_ids=["d3:1"], answer="skip")]
        out = coverage(qs, {"d1:1"})
        self.assertAlmostEqual(out["m_fail"], 1 / 3)
        self.assertEqual((out["all_sources"], out["cross"], out["cross_all"]), (1, 1, 0))

    def test_evaluator_runs_all_variants_from_one_write(self):
        e = Evaluator.__new__(Evaluator)
        e.tokenizer, e.encoder = Tokenizer(), Encoder()
        e.memory_token_budget, e.qa_top_k, e.max_prompt_tokens, e.max_response_tokens = 500, 10, 3072, 128
        e.qa_batch_size, e.qa_answer_format, e.qa_candidate_method = 1, "compact", "hybrid"
        e.mode, e.qa_reranker = "append", True
        e.config = dict(retrieval_top_k=5, reward_weights=dict(citation=.25))
        calls = []
        def extract(*args):
            calls.append(1)
            return [fact()], 1., 0., dict(detail_hits=0, detail_total=0, contradictions=0)
        e.extract_session = extract
        e._generate_input_ids = lambda *args: ([], [], '{"selected_memory_ids":[1]}')
        e._generate_qa = lambda inputs: ['{"answer":"June","citations":["test-qd1-2"]}'] * len(inputs)
        questions = [dict(qa_sign=1, question="When was Pepper adopted?", answer="June",
                          category=1, evidence_ids=["d1:2"], has_complete_evidence=True)]
        conv = dict(sample_id="test", questions_by_last_chunk={}, questions=questions,
                    chunks=[dict(turns=self.turns, session_id=1, session_time="March", chunk_sign=1)])
        with TemporaryDirectory() as temp:
            out = Path(temp)
            runs = {}
            base = e._run_conversation(conv, diagnostics=runs, snapshot_dir=out, retention=RetentionStudy(MODES))
            self.assertEqual(len(calls), 1)
            self.assertEqual(set(runs), set(MODES))
            self.assertEqual(base[0]["stored_evidence_recall"], 0)
            self.assertTrue(runs["oracle"][0]["uses_labels"])
            self.assertEqual(runs["residual"][0]["context_evidence_recall"], 1)
            self.assertEqual(runs["residual"][0]["citation_f1"], 1)
            self.assertEqual(runs["residual"][0]["gained_context_ids"], ["d1:2"])
            self.assertEqual(runs["residual"][0]["lost_context_ids"], [])
            self.assertTrue(json.loads((out / "test-oracle-memory.json").read_text())["uses_labels"])
            for mode, rows in runs.items():
                result = save_evaluation(rows, "val", mode, out / (mode + ".jsonl"))
                self.assertLessEqual(result["final_memory_tokens_mean"], 500)
                self.assertEqual(result["uses_labels"], mode == "oracle")
                self.assertEqual(result["answer_f1_delta_vs_core"], 0)
            report = json.loads((out / "test-retention.json").read_text())
            self.assertEqual(report["modes"]["residual"]["pair_hits"], 1)
            self.assertEqual(report["modes"]["core"]["pair_hits"], 0)
