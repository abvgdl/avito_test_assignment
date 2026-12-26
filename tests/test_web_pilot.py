import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from avito_price.web_pilot import read_answers, records

from avito_price.data import Dialogue, Message


class TestWebPilot(unittest.TestCase):
    def setUp(self):
        self.ds = [Dialogue(1, "hidden-id", "Goods", (Message(False, "Дам 100"),), "100")]

    def test_blind_records(self):
        r = records(self.ds)[0]
        self.assertEqual(set(r), {"id", "vertical", "lines"})
        self.assertEqual(r["id"], "D0001")
        self.assertNotIn("hidden-id", str(r))

    def test_answers(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "answers.jsonl"
            valid = dict(id="D0001", price="100", line=1, review=False)
            p.write_text(json.dumps(valid))
            self.assertEqual(read_answers([p], self.ds), ["100"])
            for rows in ([], [valid, valid], [dict(valid, id="unknown")], [dict(valid, line=0)]):
                p.write_text("\n".join(map(json.dumps, rows)))
                with self.assertRaises(ValueError):
                    read_answers([p], self.ds)
