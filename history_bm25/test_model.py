import json
from pathlib import Path
import unittest

from multidoc_eval import BM25
from .evaluate import answer_stream, retrieved_stream
from .model import BCARScale, ScaleIndex


class HistoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        texts = ["renew a driver license", "driver license fee", "medical insurance form"]
        cls.bm25 = BM25([dict(id=str(i), domain="example", doc_id=str(i // 2),
                              title="", text=text) for i, text in enumerate(texts)])
        cls.index = ScaleIndex(cls.bm25)
        cls.profiles = json.loads(Path(__file__).with_name("profiles.json").read_bytes())

    def test_first_turn_matches_upstream_and_empty_query(self):
        state = BCARScale.from_profile(self.index, self.profiles["retrieved"])
        expected = [int(p["id"]) for p, _ in self.bm25.search("license")]
        self.assertEqual(state.retrieve("license").rank().tolist(), expected)
        empty = state.retrieve("xyz")
        self.assertEqual(empty.rank().tolist(), [])
        state.observe_retrieved(empty, "posterior_top5")
        self.assertEqual(state.confidence, 0)

    def test_answer_arrives_after_ranking(self):
        first = dict(role="user", turn_id=1, text="license")
        for answer in ("driver license fee", "medical insurance form"):
            turns = [first, dict(role="agent", text=answer)]
            _, rank = next(answer_stream(self.index, turns, self.profiles["answer"]))
            self.assertEqual(rank.tolist(), [0, 1])

    def test_independent_dialogues(self):
        profile = self.profiles["retrieved"]
        users = [(1, "license"), (2, "fee")]
        prior = list(retrieved_stream(self.index, users, profile))
        again = list(retrieved_stream(self.index, users, profile))
        self.assertEqual([r.tolist() for _, r in prior], [r.tolist() for _, r in again])


if __name__ == "__main__":
    unittest.main()
