"""Qwen document checkpoints, without a model."""
from pathlib import Path
import unittest

from serve import frontend
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine


class DocumentPrefix(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "ok", max_context=32768), tok,
                           frontend.ChatTemplate(Path(__file__).with_name("chat_template.jinja")))
        self.document = [{"role": "user", "content": "record " * 1200 + "Which one?"}]

    def prepare(self, messages, req, tools=None):
        return self.svc.prepare(messages, tools, {}, 16, req=req)[0]

    def test_opt_in_and_pin_precedence(self):
        req = {}
        reference = self.prepare(self.document, req)
        self.assertNotIn("strata_prefix", req)
        self.svc.document_prefix = True
        self.assertEqual(self.prepare(self.document, req), reference)
        split = req["strata_prefix"]["tokens"]
        self.assertEqual(split, (len(reference) - 32) // 64 * 64)
        self.assertIn(f"pin={split}", StrataEngine.sampling_keys(req).split())
        explicit = {"strata_prefix": {"tokens": 501}}
        self.prepare(self.document, explicit)
        self.assertEqual(explicit["strata_prefix"], {"tokens": 501})
        later = {}
        self.prepare(self.document, later)
        self.assertNotIn("strata_prefix", later)

    def test_skip_short_messages_other_families_and_explicit_null(self):
        self.svc.document_prefix = True
        req = {}
        self.prepare([{"role": "user", "content": "short"}], req)
        self.assertNotIn("strata_prefix", req)
        null = {"strata_prefix": None}
        self.prepare(self.document, null)
        self.assertIsNone(null["strata_prefix"])
        oneshot = {"strata_checkpoint": False}
        self.prepare(self.document, oneshot)
        self.assertNotIn("strata_prefix", oneshot)
        self.svc.family = "qwen4"
        self.prepare(self.document, req)
        self.assertNotIn("strata_prefix", req)

    def test_repeated_interior_edit_needs_two_matches_and_same_ending(self):
        self.svc.document_prefix = True
        ids = [7] * 6144
        tail = 6080
        self.assertEqual(self.svc._document_checkpoint(ids), tail)
        for token, expected in ((8, tail), (9, 4096)):
            ids[4111] = token
            self.assertEqual(self.svc._document_checkpoint(ids), expected)
        ids[4111] = 10
        ids[-200] = 11
        self.assertEqual(self.svc._document_checkpoint(ids), tail)

    def test_agent_prefix_uses_the_existing_message_boundary(self):
        self.svc.document_prefix = True
        msgs = self.document + [{"role": "user", "content": "What does this say?"}]
        tools = [{"name": "f", "parameters": {"type": "object", "properties": {}}}]
        req = {}
        ids = self.prepare(msgs, req, tools)
        expected = self.svc.resolve_prefix({"messages": 1}, msgs, tools, {}, ids)
        self.assertTrue(expected.get("tokens"))
        self.assertEqual(req["strata_prefix"], expected)


if __name__ == "__main__":
    unittest.main()
