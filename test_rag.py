import unittest
from rag import classify, solve

DOCS = [("Ada", "Ada visited Paris."), ("Paris", "Paris is in France."),
        ("France", "France borders Belgium.")]


def forbidden(*args):
    raise AssertionError("unexpected inference")


class PipelineTests(unittest.TestCase):
    def test_categories(self):
        self.assertEqual(classify("Who visited Paris?"), "knowledge-dependent")
        self.assertEqual(classify("Who visited both Paris and Rome?"), "complex")
        self.assertEqual(classify("4 * 6"), "simple")

    def test_fixed(self):
        row = solve("Where did Ada travel?", DOCS, reader=lambda *_: ("UNKNOWN", 1, 1))
        self.assertEqual(row["attempts"], 1)
        self.assertIsNone(row["prediction"])
