import unittest
from unittest.mock import patch

from avito_price.prompt_metrics import agreement, paired_interval
from avito_price.prompt_pilot import prompt, select

from avito_price.data import VERTICALS, Dialogue


class TestPrompts(unittest.TestCase):
    def test_splits(self):
        ds = [Dialogue(i, str(i), v, (), "100") for i, v in enumerate(VERTICALS * 110)]
        pilot = select(ds, "pilot")
        remaining = select(ds, "remaining")
        self.assertEqual(len(pilot), 400)
        self.assertEqual(len(remaining), 40)
        self.assertFalse(set(pilot) & set(remaining))

    @patch("avito_price.prompt_pilot.examples", return_value="examples")
    def test_nested_prompts(self, examples):
        one, two, three = [prompt(p, None) for p in ("P1", "P2", "P3")]
        self.assertEqual(one + "examples", two)
        self.assertTrue(three.startswith(two))
        self.assertEqual(three.count("examples"), 1)

    def test_rank(self):
        ds = [Dialogue(0, "id", "Goods", (), "100")]
        bundle = dict(ids=["id"], answers={"a": ["100"], "b": ["200"]})
        for price, expected in [("100", 1), ("200", 0), ("NONE", 0.5)]:
            self.assertEqual(agreement(ds, [price], bundle)["agreement"], expected)
        self.assertEqual(paired_interval(ds, ["100"], ["100"], 10), [0, 0])

    def test_examples_require_opt_in(self):
        from types import SimpleNamespace

        from avito_price.prompt_pilot import run

        for profile in ("P2", "P3"):
            with self.assertRaisesRegex(ValueError, "allow-train-examples"):
                run(SimpleNamespace(profile=profile, send=True, allow_train_examples=False))

    def test_paired_contrast(self):
        from avito_price.prompt_metrics import contrast

        ds = [Dialogue(i, str(i), v, (), "100") for i, v in enumerate(VERTICALS)]
        diff = contrast(ds, ["NONE"] * 4, ["100"] * 4)
        self.assertEqual(diff["interval"], [1, 1])
        self.assertEqual(diff["delta"], 1)
        self.assertEqual((diff["fixed"], diff["broken"], diff["changed"]), (4, 0, 4))
        with self.assertRaises(ValueError):
            contrast(ds, [], [])
