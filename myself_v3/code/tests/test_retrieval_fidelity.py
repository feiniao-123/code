from __future__ import annotations

import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_qa_reranker_sft import read_trajectories

from memoryr2_v1.branching import local_branch_advantages
from memoryr2_v1.fidelity import extractor_probe_cases, fact_fidelity, score_probe
from memoryr2_v1.memory import MemoryBank
from memoryr2_v1.prompts import align_manager_supervision, build_manager_prompt, pack_answer_context


class ConstantVector:
    def __matmul__(self, other):
        return 0.5


class Encoder:
    def cached(self, text):
        return ConstantVector()


class WordTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return list(range(len(messages[0]["content"].split())))


def row(identifier, text, dia_id):
    return {"memory_id": identifier, "fact_text": text, "sources": [{"dia_id": dia_id}]}


def incoming(dia_id, subject, predicate, obj):
    return {
        "dia_id": dia_id, "fact_id": dia_id, "fact_text": f"{subject} {predicate} {obj}.",
        "fact": {
            "subject": subject, "predicate": predicate, "object": obj,
            "attributive": 0, "adverbial": 0, "complement": 0,
        },
    }


class MemoryQualityTests(unittest.TestCase):
    def test_replay_accepts_citation_count_changes_but_checks_written_content(self):
        bank = MemoryBank("conv-43", 5, Encoder(), len, 1024)
        add = bank.apply({"operation": "ADD"}, incoming("d1:1", "Mira", "owns", "a dog"), set(), 1, "add")
        target = add["affected_memory_id"]
        bank.mark_citations([target])
        update = bank.apply(
            {"operation": "UPDATE", "memory_id": target},
            incoming("d2:1", "Mira", "owns", "two dogs"), {target}, 2, "update",
        )
        self.assertFalse(update["error"])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "actions.jsonl"
            rows = [{"epoch": 1, "role": "manager", "branch_replay": False,
                     "sample_id": "conv-43", "operation_event": event} for event in (add, update)]
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            path.with_name("questions.jsonl").write_text(json.dumps({
                "epoch": 1, "sample_id": "conv-43", "memory_records_at_end": 1,
            }), encoding="utf-8")
            restored, = read_trajectories([path], 1, {"conv-43"}).values()
            self.assertEqual(restored[target]["fact_text"], "Mira owns two dogs.")
            update["before"]["fact_text"] = "Wrong previous text."
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Out-of-order"):
                read_trajectories([path], 1, {"conv-43"})

    def test_dates_and_negation_are_checked_with_their_context(self):
        turns = [{"dia_id": "d1:1", "speaker": "Mira",
                  "text": "I confirmed March 4 and April 8, but did not approve the menu."}]
        facts = [{"dia_id": "d1:1", "fact_text": "Mira confirmed March 8 and April 4."},
                 {"dia_id": "d1:1", "fact_text": "Mira did not approve a venue."}]
        quality = fact_fidelity(facts, turns, {"d1:1"})
        self.assertEqual(quality["detail_hits"], 0)
        self.assertEqual(quality["contradictions"], 1)
        facts[0]["fact_text"] = "Mira confirmed March 4 and April 8."
        facts[1]["fact_text"] = "Mira did not approve the menu."
        self.assertEqual(fact_fidelity(facts, turns, {"d1:1"})["detail_hits"], quality["detail_total"])

    def test_hybrid_recovers_names_and_deduplicates_same_source(self):
        memory = MemoryBank("demo", 5, Encoder(), len, 1000)
        memory.records = {
            item["memory_id"]: item for item in (
                row("m1", "The exhibit was opened.", "d1:1"),
                row("m2", "Mira restored the exhibit.", "d2:1"),
                row("m3", "Mira restored the exhibit.", "d2:1"),
                row("m4", "Mira restored the exhibit.", "d3:1"),
            )
        }
        self.assertEqual(memory.answer_context("Who is Mira?", 1, method="vector")[0]["memory_id"], "m1")
        ranked = memory.answer_context("Who is Mira?", 3)
        self.assertEqual([item["memory_id"] for item in ranked], ["m2", "m4", "m1"])

    def test_packer_skips_overlong_item_and_keeps_later_item_intact(self):
        tokenizer = WordTokenizer()
        short = row("short", "Mira restored it.", "d1:2")
        long = row("long", "word " * 100, "d1:1")
        ids, expected = pack_answer_context(tokenizer, "Who restored it?", [short], 100)
        packed_ids, packed = pack_answer_context(tokenizer, "Who restored it?", [long, short], len(ids))
        self.assertEqual(packed_ids, ids)
        self.assertEqual(packed, expected)
        self.assertEqual(packed, [short])

    def test_packer_fills_top_k_from_lower_ranked_records(self):
        memory = MemoryBank("demo", 5, Encoder(), len, 1000)
        memory.records = {
            "m1": row("m1", "word " * 100, "d1:1"),
            "m2": row("m2", "Mira restored it.", "d1:2"),
        }
        pool = memory.answer_context("Who restored it?", None, method="vector")
        skipped = []
        _, packed = pack_answer_context(WordTokenizer(), "Who restored it?", pool, 100, top_k=1, skipped_ids=skipped)
        self.assertEqual([item["memory_id"] for item in packed], ["m2"])
        self.assertEqual(skipped, ["m1"])

    def test_evidence_candidates_keep_distinct_claims_with_one_source(self):
        memory = MemoryBank("demo", 5, Encoder(), len, 1000)
        memory.records = {
            "m1": row("m1", "Audrey owns three dogs.", "d1:1"),
            "m2": row("m2", "Audrey owns two cats.", "d1:1"),
            "m3": row("m3", "Audrey owns two cats.", "d1:1"),
            "m4": row("m4", "Audrey moved to Spain.", "d1:2"),
        }
        self.assertEqual([item["memory_id"] for item in memory.evidence_candidates({"d1:1"})], ["m1", "m2"])

    def test_update_drops_overwritten_source_despite_keep_request(self):
        memory = MemoryBank("demo", 5, Encoder(), len, 1000)
        old = incoming("d1:1", "Audrey", "owns", "three dogs")
        new = incoming("d2:1", "Andrew", "started", "a new job")
        event = memory.apply({"operation": "ADD"}, old, set(), 1, "old-manager")
        target = event["affected_memory_id"]
        event = memory.apply(
            {"operation": "UPDATE", "memory_id": target, "keep_source_dia_ids": ["d1:1"]},
            new, {target}, 2, "new-manager", "new-matcher",
        )
        self.assertEqual(event["operation"], "UPDATE")
        self.assertEqual(event["after"]["fact_text"], new["fact_text"])
        self.assertEqual(list(event["after"]["source_actions"]), ["d2:1"])
        self.assertEqual([source["dia_id"] for source in event["after"]["sources"]], ["d2:1"])

    def test_update_keeps_complete_claims_and_rejects_unsupported_text(self):
        memory = MemoryBank("demo", 5, Encoder(), len, 1000)
        old = incoming("d1:1", "Audrey", "owns", "three dogs")
        new = incoming("d2:1", "Audrey", "named them", "Pepper, Panda, and Precious")
        event = memory.apply({"operation": "ADD"}, old, set(), 1, "old-manager")
        target = event["affected_memory_id"]
        operation = {"operation": "UPDATE", "memory_id": target, "keep_source_dia_ids": ["d1:1"]}
        bad = memory.apply({**operation, "fact_text": "Audrey owns two dogs."}, new, {target}, 2, "bad")
        self.assertEqual(bad["operation"], "INVALID")
        self.assertEqual(memory.records[target]["fact_text"], old["fact_text"])
        event = memory.apply(
            {**operation, "fact_text": f"{old['fact_text']}\n{new['fact_text']}"},
            new, {target}, 2, "good",
        )
        self.assertEqual(event["after"]["source_claims"], {
            "d1:1": [old["fact_text"]], "d2:1": [new["fact_text"]],
        })

    def test_same_source_replacement_drops_old_action_lineage(self):
        memory = MemoryBank("demo", 5, Encoder(), len, 1000)
        old = incoming("d1:1", "Audrey", "owns", "three dogs")
        new = incoming("d1:1", "Audrey", "owns", "two cats")
        target = memory.apply({"operation": "ADD"}, old, set(), 1, "old-manager")["affected_memory_id"]
        event = memory.apply(
            {"operation": "UPDATE", "memory_id": target, "keep_source_dia_ids": ["d1:1"]},
            new, {target}, 1, "new-manager",
        )
        self.assertEqual(event["after"]["source_actions"], {"d1:1": ["new-manager"]})

    def test_manager_supervision_rewrites_older_free_form_update_labels(self):
        memory = MemoryBank("demo", 5, Encoder(), len, 1000)
        old = incoming("d1:1", "Audrey", "owns", "three dogs")
        new = incoming("d2:1", "Audrey", "named them", "Pepper, Panda, and Precious")
        target = memory.apply({"operation": "ADD"}, old, set(), 1, "old-manager")["affected_memory_id"]
        prompt = build_manager_prompt(new, [memory.records[target]], 1000)
        _, operation = align_manager_supervision(prompt, {
            "operation": "UPDATE", "memory_id": target, "keep_source_dia_ids": ["d1:1"],
            "fact_text": "Audrey named her three dogs Pepper, Panda, and Precious.",
        })
        event = memory.apply(operation, new, {target}, 2, "new-manager")
        self.assertEqual(event["operation"], "UPDATE")
        self.assertEqual(set(event["after"]["source_claims"]), {"d1:1", "d2:1"})

    def test_source_hit_does_not_hide_missing_names_or_wrong_details(self):
        turns = [
            {"dia_id": "d1:1", "speaker": "Mira", "text": "I have three dogs named Pippin, Fern, and Nova."},
            {"dia_id": "d1:2", "speaker": "Owen", "text": "I did not approve the revised exhibit."},
        ]
        facts = [
            {"dia_id": "d1:1", "fact_text": "Owen has two dogs."},
            {"dia_id": "d1:2", "fact_text": "Owen approved the revised exhibit."},
        ]
        quality = fact_fidelity(facts, turns, {"d1:1"})
        self.assertEqual(quality["detail_total"], 4)
        self.assertEqual(quality["detail_hits"], 0)
        self.assertEqual(quality["contradictions"], 1)
        facts[1]["fact_text"] = "Owen approve the revised exhibit."
        self.assertEqual(fact_fidelity(facts, turns, {"d1:1"})["contradictions"], 2)

    def test_swapping_numbers_between_objects_is_reported_as_a_contradiction(self):
        turns = [{"dia_id": "d1:1", "speaker": "Audrey", "text": "I have three dogs and two cats."}]
        correct = [{"dia_id": "d1:1", "fact_text": "Audrey has three dogs and two cats."}]
        swapped = [{"dia_id": "d1:1", "fact_text": "Audrey has two dogs and three cats."}]
        self.assertEqual(fact_fidelity(correct, turns, {"d1:1"}), {
            "detail_hits": 2, "detail_total": 2, "contradictions": 0,
        })
        self.assertEqual(fact_fidelity(swapped, turns, {"d1:1"}), {
            "detail_hits": 0, "detail_total": 2, "contradictions": 1,
        })

    def test_holdout_flags_actor_swap_even_if_both_names_appear(self):
        chunk, required, forbidden = list(extractor_probe_cases())[1]
        source_id = chunk["session_evidences"][0]
        correct = [
            {"dia_id": source_id, "fact_text": "Marta collected the instruments."},
            {"dia_id": source_id, "fact_text": "Kiran locked the studio."},
        ]
        swapped = [
            {"dia_id": source_id, "fact_text": "Kiran collected the instruments."},
            {"dia_id": source_id, "fact_text": "Marta locked the studio."},
        ]
        self.assertTrue(score_probe(correct, source_id, required, forbidden)["passed"])
        self.assertEqual(len(score_probe(swapped, source_id, required, forbidden)["conflicting"]), 2)

    def test_local_branch_compares_four_samples_without_distinct_cards(self):
        scores = local_branch_advantages(
            [0.1, 0.1, 0.1, 0.4], ["common", "common", "common", "rare"],
            weight=0.1, value_scale=0.5, std_floor=0.1, clip=2.0,
        )
        self.assertGreater(scores[-1]["adjustment"], 0)
        self.assertGreater(scores[-1]["advantage"], 0)
        self.assertLess(scores[0]["advantage"], 0)


if __name__ == "__main__":
    unittest.main()
