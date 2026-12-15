import json
import unittest

from memoryr2_v1.json_utils import parse_qa_response
from memoryr2_v1.prompts import build_answer_prompt, pack_answer_context


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return list(messages[0]["content"].encode())


class QAAnswerFormatTests(unittest.TestCase):
    def test_duplicate_fields_cannot_change_answer_or_citations(self):
        for answer_format in ("compact", "legacy"):
            result = parse_qa_response('{"answer":"first","citations":["m1"],"answer":"second"}', answer_format)
            self.assertFalse(result.format_valid)
            self.assertEqual((result.answer, result.citations, result.status), ("", [], "format_error"))

    def test_plain_abstention_is_classified_separately_from_format_validity(self):
        result = parse_qa_response("I don't know.")
        self.assertEqual(result.status, "abstained")
        self.assertFalse(result.format_valid)

    def test_compact_answer_and_citations(self):
        response = parse_qa_response('{"answer":"  Last week ","citations":["m1","m2"]}')
        self.assertEqual((response.answer, response.citations), ("Last week", ["m1", "m2"]))
        self.assertTrue(response.format_valid)
        self.assertEqual(response.status, "answered")

    def test_recovers_only_a_complete_leading_answer_in_a_damaged_envelope(self):
        fence = chr(96) * 3
        recovered = parse_qa_response(fence + 'json\n{"answer":"Last week","citations":["m1"')
        self.assertEqual(recovered.answer, "Last week")
        self.assertEqual(recovered.citations, [])
        self.assertFalse(recovered.format_valid)
        for text in ('{"wrapper":{"answer":"fake","citations":["m1"]}',
                     '{"answer":"Last wee', '{"answer":{"content":"Last week"},"citations":[]}'):
            with self.subTest(text=text):
                response = parse_qa_response(text)
                self.assertEqual((response.answer, response.citations), ("", []))
                self.assertEqual(response.status, "format_error")

    def test_malformed_citations_are_visible_without_erasing_the_answer(self):
        response = parse_qa_response('{"answer":"Last week","citations":[{"id":"m1"},"m2"]}')
        self.assertEqual((response.answer, response.citations), ("Last week", ["m2"]))
        self.assertFalse(response.format_valid)

    def test_empty_output_is_distinct_from_explicit_abstention(self):
        refusal = parse_qa_response(json.dumps({"answer": "I don't know", "citations": []}))
        self.assertEqual(refusal.status, "abstained")
        self.assertTrue(refusal.format_valid)
        self.assertEqual(parse_qa_response('').status, "empty")
        self.assertEqual(parse_qa_response('{"answer":" ", "citations":[]}').status, "empty")

    def test_legacy_mode_keeps_preexisting_answer_and_citation_parsing(self):
        response = parse_qa_response(
            '{"answer":"Last week","reason":"They said so","citations":[{"id":"m1"}]}', "legacy",
        )
        self.assertEqual((response.answer, response.reason, response.citations), ("Last week", "They said so", ["m1"]))
        self.assertFalse(response.format_valid)

    def test_prompt_formats_keep_the_same_ordered_visible_records(self):
        bank = [
            {"memory_id": memory_id, "fact_text": text, "sources": [{"dia_id": "d1:1"}]}
            for memory_id, text in (("m2", "Last week"), ("m1", "A dress"))
        ]
        _, visible = pack_answer_context(Tokenizer(), "When?", bank, 1000, answer_format="legacy")
        compact = build_answer_prompt("When?", visible)
        legacy = build_answer_prompt("When?", visible, "legacy")
        self.assertEqual(compact.split("Memories:\n")[1], legacy.split("Memories:\n")[1])
        self.assertLess(compact.index('"memory_id":"m2"'), compact.index('"memory_id":"m1"'))
        self.assertIn('{"answer":"short answer","citations":', compact)
        self.assertIn("answer, reason, and citations", legacy)
