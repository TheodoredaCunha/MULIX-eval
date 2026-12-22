import io
import json
import unittest

from unittest.mock import patch

from evaluate_retrieval import caption_metadata, rank


class RetrievalTests(unittest.TestCase):
    def test_caption_pairs_follow_location(self):
        a = [{"location": p, "main_caption": "A " + p} for p in ("x", "y")]
        b = [{"location": p, "main_caption": "B " + p} for p in ("y", "x")]
        with patch("evaluate_retrieval.load", side_effect=[a, b]):
            pairs = caption_metadata()
        self.assertEqual(pairs["x"], {"main_caption_A": "A x", "main_caption_B": "B x"})
        with patch("evaluate_retrieval.load", side_effect=[a, b[:1]]):
            with self.assertRaises(ValueError):
                caption_metadata()

    def test_multiple_relevant_tracks(self):
        output = io.StringIO()
        metrics = rank([[.8, .7, .9]], ["major"], ["a", "b", "c"],
                       ["major"], ["minor", "major", "major"], output)
        self.assertEqual(metrics["hit@1"], 1)
        self.assertEqual(metrics["recall@1"], .5)
        self.assertAlmostEqual(metrics["mAP"], (1 + 2 / 3) / 2)
        self.assertEqual(json.loads(output.getvalue())["top10"][0]["candidate"], "c")

    def test_single_target_per_track(self):
        metrics = rank([[.9, .1], [.7, .3]], ["a", "b"], ["major", "minor"],
                       ["major", "minor"], ["major", "minor"], io.StringIO())
        self.assertEqual(metrics["MRR"], .75)
        self.assertEqual(metrics["mAP"], .75)
        self.assertEqual(metrics["hit@1"], .5)
        self.assertNotIn("recall@5", metrics)


if __name__ == "__main__":
    unittest.main()
