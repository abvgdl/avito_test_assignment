import hashlib
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from avito_price import pseudo_labels as pl
from avito_price.data import Dialogue, Message, write_csv


class TestPseudo(unittest.TestCase):
    d = Dialogue(0, "private-id", "Services", (
        Message(True, "700"), Message(False, "Дам 500 @private")
    ), "hidden-gold")

    def test_blind(self):
        prompt = str(pl.messages(self.d))
        for secret in ("private", "hidden-gold"):
            self.assertNotIn(secret, prompt)
        self.assertIn("BUYER", prompt)

    def test_span(self):
        def label(line, price):
            return pl.validate(self.d, dict(line=line, price=price, review=False))

        self.assertEqual(label(2, "500"), ("500", 2, 4, 7, False))
        self.assertEqual(label(0, "NONE")[0], "NONE")
        for pair in [(1, "700"), (2, "500 ₽"), (2, "NONE"), (2, "private"), (0, "500")]:
            with self.assertRaises(ValueError):
                label(*pair)

    @patch.dict(os.environ, VOIDLUV_API_KEY="fake")
    @patch.object(pl, "request_label", return_value=(("500", 2, 4, 7, False), "mock", {}))
    def test_resume_and_score(self, call):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = [self.d]
            with self.assertRaises(ValueError):
                pl.run_labels(ds, root, "mock", False, "pilot")
            call.assert_not_called()
            for split in ("pilot", "val"):
                pl.run_labels(ds, root, "mock", True, split)
            call.assert_called_once()
            refs = {}
            paths = []
            for i, target in enumerate(("NONE", "500")):
                p = root / f"{i}.csv"
                write_csv(p, ["chat_id", "target_price"], [(self.d.chat_id, target)])
                paths.append(p)
                refs[hashlib.sha256(p.read_bytes()).hexdigest()] = (str(i), i / 4)
            with patch.object(pl, "STEPIK", refs):
                scores = pl.evaluate(ds, root / "val.csv", paths, "test")
                self.assertTrue(scores["stepik_order_preserved"])
                self.assertEqual(scores["proxy_scores"][str(paths[1])]["delta"], 0)
            with self.assertRaises(ValueError):
                pl.aligned(paths[0], ds * 2, "target_price")

    @patch.dict(os.environ, VOIDLUV_API_KEY="fake")
    @patch.object(pl, "request_label", return_value=(("500", 2, 4, 7, False), "mock", {"total_tokens": 100}))
    def test_shared_budget(self, call):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            reserve = sum(len(m["content"].encode()) for m in pl.messages(self.d)) + 64 + pl.MAX_OUTPUT
            with self.assertRaises(RuntimeError):
                pl.run_labels([self.d], root, "a", True, "pilot", 1)
            call.assert_not_called()
            pl.run_labels([self.d], root, "a", True, "pilot", reserve)
            pl.run_labels([self.d], root, "a", True, "val", reserve)
            with self.assertRaises(RuntimeError):
                pl.run_labels([self.d], root, "b", True, "test", reserve)
            call.assert_called_once()
