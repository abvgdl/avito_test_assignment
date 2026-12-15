import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from avito_price.data import Dialogue, Message, NONE
from avito_price.decoder_data import choose_k, record
from avito_price.decoder_metrics import cascade_answers, compare
from avito_price.decoder_prompt import build_prompt, parse_response
from avito_price.llm_decoder import decode_mode


class DecoderExperimentTest(unittest.TestCase):
    def setUp(self):
        self.dialogue = Dialogue(0, "chat", "Services", (
            Message(True, "Предложите цену"), Message(False, "500 дорого, могу 300"),
        ), "300")
        start = self.dialogue.messages[1].text.index("300")
        self.choices = [{"message_index": 1, "start": 0, "end": 3, "text": "500", "score": 0.6},
                        {"message_index": 1, "start": start, "end": start + 3, "text": "300", "score": 0.55}]

    def test_strict_ids_and_evidence(self):
        self.assertEqual(parse_response(" ID: 2 ", "direct_id", 2, 2), 2)
        self.assertIsNone(parse_response("ID: 0", "direct_id", 2, 2))
        self.assertIsNone(parse_response("ID: 3", "direct_id", 2, 2))
        self.assertIsNone(parse_response("ID: 2, цена 300", "direct_id", 2, 2))
        self.assertIsNone(parse_response("ID: 2", "evidence_then_id", 2, 2))
        self.assertIsNone(parse_response("ОПОРА: 3 | РОЛЬ: предложение\nID: 2", "evidence_then_id", 2, 2))
        self.assertEqual(parse_response("ОПОРА: 2 | РОЛЬ: предложение\nID: 2", "evidence_then_id", 2, 2), 2)

    def test_prompt_uses_one_based_roles_and_fixed_candidates(self):
        direct = build_prompt(self.dialogue, self.choices, [], "direct_id")
        evidence = build_prompt(self.dialogue, self.choices, [], "evidence_then_id")
        self.assertEqual(direct[-1], evidence[-1])
        self.assertIn('2. BUYER "500 дорого, могу 300"', direct[-1]["content"])
        self.assertIn('2. Реплика 2, фрагмент "300"', direct[-1]["content"])

    def test_fallback_frozen_none_coverage_and_cascade(self):
        valid = record(self.dialogue, self.choices, True, 0.5)
        no_price = Dialogue(1, "other", "Services", self.dialogue.messages, "300")
        rows = [valid, record(no_price, self.choices, False, 0.02)]
        self.assertEqual(choose_k(rows, 1, 0.005)[0], 2)

        class FakeDecoder:
            settings = {"name": "fixture"}

            def __init__(self):
                self.calls = 0

            def generate(self, _prompt):
                self.calls += 1
                return {"response": "2", "status": "generated"}

            def memory(self):
                return {}

        mock = FakeDecoder()
        with TemporaryDirectory() as output:
            lock = {"k": 2, "rows_sha256": "fixture"}
            args = (mock, [self.dialogue, no_price], rows, [], lock, "direct_id", Path(output))
            answers = decode_mode(*args)
            self.assertEqual(decode_mode(*args), answers)
            self.assertEqual(mock.calls, 1)
            self.assertEqual([item["prediction"] for item in answers], ["300", NONE])
            report = compare([self.dialogue, no_price], rows, answers, 2, replicates=32)
            self.assertEqual(report["counts"]["Services"]["improved"], 1)
            self.assertEqual(report["counts"]["Services"]["decoder_top1"], 1)
            self.assertEqual(cascade_answers(rows, answers, 2, 0.02)[0]["prediction"], "500")
            with self.assertRaisesRegex(ValueError, "changed prompts"):
                decode_mode(*args[:4], {**lock, "k": 1}, *args[5:])
