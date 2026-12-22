import io
import json
import unittest

from unittest.mock import patch

from evaluate_retrieval import caption_metadata, chord_prompt_metadata, rank


class RetrievalTests(unittest.TestCase):
    def test_chord_prompts_merge_splits_and_preserve_text(self):
        rows = [{"location": "x", "prompt_ch": "The chord sequence is C."},
                {"location": "y", "prompt_ch": " "}]
        with patch("evaluate_retrieval.load", side_effect=[rows, rows[::-1]]):
            tracks = chord_prompt_metadata()
        self.assertEqual(tracks, {"x": {"prompt_ch": "The chord sequence is C."},
                                  "y": {"prompt_ch": None}})
        with patch("evaluate_retrieval.load", side_effect=[rows, [{"location": "x", "prompt_ch": "D"}]]):
            with self.assertRaises(ValueError):
                chord_prompt_metadata()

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
        self.assertNotIn("hit@10", metrics)
        self.assertEqual(metrics["recall@1"], .5)
        self.assertAlmostEqual(metrics["mAP"], (1 + 2 / 3) / 2)
        self.assertEqual(json.loads(output.getvalue())["top10"][0]["candidate"], "c")

    def test_single_target_per_track(self):
        metrics = rank([[.9, .1], [.7, .3]], ["a", "b"], ["major", "minor"],
                       ["major", "minor"], ["major", "minor"], io.StringIO())
        self.assertEqual(metrics["MRR"], .75)
        self.assertEqual(metrics["mAP"], .75)
        self.assertEqual(metrics["recall@1"], .5)
        self.assertNotIn("recall@5", metrics)

    def test_hit_cutoffs_include_boundary_ranks(self):
        candidates = list(range(1, 52))
        targets = [10, 11, 50, 51]
        scores = [[-i for i in candidates] for _ in targets]
        metrics = rank(scores, targets, candidates, targets, candidates, io.StringIO())
        self.assertEqual(metrics["hit@10"], .25)
        self.assertEqual(metrics["hit@50"], .75)
        self.assertNotIn("hit@1", metrics)


if __name__ == "__main__":
    unittest.main()
