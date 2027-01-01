"""Exercise routing and scoring with deterministic readers and no network calls."""
import unittest
from experiment import score, summarize
from rag import classify, solve

DOCS = [("Ada", "Ada visited Paris."), ("Paris", "Paris is in France."),
        ("France", "France borders Belgium.")]


def forbidden(*args):
    """Fail immediately if a path that should skip inference calls the reader."""
    raise AssertionError("unexpected inference")


class PipelineTests(unittest.TestCase):
    """Check retrieval decisions and their recorded costs against a small corpus."""
    def test_direct(self):
        """Arithmetic and text transforms should spend no search or model tokens."""
        for q, answer in [("What is 15 - 7?", "8"), ("reverse abc", "cba")]:
            row = solve(q, DOCS, reader=forbidden)
            self.assertEqual((row["prediction"], row["attempts"], row["tokens"]), (answer, 0, 0))

    def test_categories(self):
        """Cover the three routing branches using only question text."""
        self.assertEqual(classify("Who visited Paris?"), "knowledge-dependent")
        self.assertEqual(classify("Who visited both Paris and Rome?"), "complex")
        self.assertEqual(classify("4 * 6"), "simple")

    def test_bridge(self):
        """An UNKNOWN response triggers expansion through Paris and another call."""
        replies = iter(["UNKNOWN", "France"])
        result = solve("Where did Ada travel?", DOCS, threshold=.4,
                       reader=lambda *_: (next(replies), 10, 1))
        self.assertIn("paris", result["trace"][1]["query"])
        self.assertEqual(result["prediction"], "France")
        self.assertEqual(result["tokens"], 22)

    def test_budget_and_guard(self):
        """Reject an unsupported city and stop after two searches."""
        row = solve("Where did Ada travel?", DOCS, attempts=2, threshold=.4,
                    reader=lambda *_: ("Madrid", 10, 2))
        self.assertEqual(row["attempts"], 2)
        self.assertTrue(row["abstained"])

    def test_fixed(self):
        """The baseline must stop after one search even when the reader abstains."""
        row = solve("Where did Ada travel?", DOCS, False, reader=lambda *_: ("UNKNOWN", 1, 1))
        self.assertEqual(row["attempts"], 1)
        self.assertIsNone(row["prediction"])

    def test_low_confidence(self):
        """Weak keyword overlap and empty corpora should both skip generation."""
        row = solve("Ada underwater spaceship?", DOCS, threshold=.9, reader=forbidden)
        self.assertTrue(row["abstained"])
        self.assertEqual(row["trace"][0]["failure"], "low_confidence")
        self.assertIsNone(solve("Unknown?", [], reader=forbidden)["prediction"])

    def test_scoring(self):
        """Check partial credit, special answers and the final abstention count."""
        self.assertEqual(score("The Tower!", "tower"), (1, 1))
        self.assertEqual(score("yes", "yes please"), (0, 0))
        self.assertEqual(score(None, "anything"), (0, 0))
        self.assertAlmostEqual(score("New York", "York")[1], 2/3)
        row = solve("Who is Ada?", [], reader=forbidden)
        stats = summarize([dict(row, em=0, f1=0)])
        self.assertEqual(stats["failures"], {"no_more_evidence": 1})
