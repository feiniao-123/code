import unittest
from memoryr2_v1.memory import MemoryBank
from memoryr2_v1.residual import read_view


class Online(unittest.TestCase):
    def setUp(self):
        self.bank = MemoryBank("sample", 4, None, len, 1200, {"fraction": .25})
        self.fact = dict(dia_id="d1:1", fact_text="Audrey owns dogs.",
                         source_text="Audrey owns dogs named Pepper and Panda.",
                         fact=dict(subject="Audrey", predicate="owns", object="dogs",
                                   attributive=0, adverbial=0, complement=0))
        self.mid = self.bank.apply({"operation":"ADD"}, self.fact, set(), 1, "a")["affected_memory_id"]

    def test_snapshot(self):
        b = self.bank
        self.assertIn("Pepper", read_view(b.records[self.mid])["fact_text"])
        branch = MemoryBank.from_state(b.export_state(), None, len, b.budget)
        branch.apply(dict(operation="DELETE", memory_id=self.mid), self.fact, {self.mid}, 2, "b")
        self.assertEqual((branch.tokens_used, branch.residual_tokens), (0, 0))
        self.assertTrue(b.residual_tokens)
        self.assertEqual(b.tokens_used, b.core_cost(b.records[self.mid])+b.residual_tokens)

    def test_reclaim(self):
        b = self.bank
        b.budget = 2 * b.core_cost(b.records[self.mid])
        b.apply(dict(operation="ADD"), self.fact, set(), 2, "c")
        self.assertEqual(len(b.records), 2)
        self.assertEqual(b.tokens_used, b.budget)
        self.assertEqual(b.residual_tokens, 0)
        state = b.export_state()
        self.assertTrue(b.apply(dict(operation="ADD"), self.fact, set(), 3, "z")["error"])
        self.assertEqual(state, b.export_state())

    def test_replace(self):
        b = self.bank
        new = dict(self.fact, dia_id="d2:1", fact_text="Audrey owns cats.", source_text="Audrey owns cats.")
        result = b.apply(dict(operation="UPDATE", memory_id=self.mid), new, {self.mid}, 2, "u")
        self.assertFalse(result["error"])
        self.assertNotIn("Pepper", str(b.export_state()))
        self.assertEqual(b.tokens_used, b.core_cost(b.records[self.mid]))
