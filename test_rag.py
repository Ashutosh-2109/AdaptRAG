import unittest
from rag import classify, solve

DOCS = [("Ada", "Ada visited Paris."), ("Paris", "Paris is in France."),
        ("France", "France borders Belgium.")]


def forbidden(*args):
    raise AssertionError("unexpected inference")


class PipelineTests(unittest.TestCase):
    def test_direct(self):
        for q, answer in [("What is 15 - 7?", "8"), ("reverse abc", "cba")]:
            row = solve(q, DOCS, reader=forbidden)
            self.assertEqual((row["prediction"], row["attempts"], row["tokens"]), (answer, 0, 0))

    def test_categories(self):
        self.assertEqual(classify("Who visited Paris?"), "knowledge-dependent")
        self.assertEqual(classify("Who visited both Paris and Rome?"), "complex")
        self.assertEqual(classify("4 * 6"), "simple")

    def test_fixed(self):
        row = solve("Where did Ada travel?", DOCS, False, reader=lambda *_: ("UNKNOWN", 1, 1))
        self.assertEqual(row["attempts"], 1)
        self.assertIsNone(row["prediction"])

    def test_low_confidence(self):
        row = solve("Ada underwater spaceship?", DOCS, threshold=.9, reader=forbidden)
        self.assertTrue(row["abstained"])
        self.assertEqual(row["trace"][0]["failure"], "low_confidence")
        self.assertIsNone(solve("Unknown?", [], reader=forbidden)["prediction"])
