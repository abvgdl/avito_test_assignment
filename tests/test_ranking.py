import unittest

from avito_price.candidates import extract_candidates
from avito_price.data import NONE, Dialogue, Message
from avito_price.metrics import ranking_metrics
from avito_price.ranking import predict, rank


class RankingTest(unittest.TestCase):
    def test_conditional_recall_and_exact_output_after_threshold(self):
        dialogues = [
            Dialogue(0, "1", "Goods", (Message(False, "5 000 или 4000"),), "5 000"),
            Dialogue(1, "2", "Goods", (Message(True, "3 000"),), "3 000"),
            Dialogue(2, "3", "Goods", (Message(False, "600"),), NONE),
        ]
        candidates = [extract_candidates(dialogue, "numeric") for dialogue in dialogues]
        ranked = rank(candidates, [[0.6, 0.4], [], [0.3]])
        self.assertEqual(predict(ranked, 0.5), ["5 000", NONE, NONE])
        metrics = ranking_metrics(dialogues, ranked)["overall"]
        self.assertEqual(metrics["recall_at_k"][1], 0.5)
        self.assertEqual(metrics["recall_at_k_given_coverage"][1], 1.0)
