import io
import json
import unittest

from unittest.mock import patch

from evaluate_retrieval import caption_metadata, chord_prompt_metadata, key_relation, rank, select_task, select_variants


class RetrievalTests(unittest.TestCase):
    def test_both_runs_same_task_and_timestamp(self):
        from evaluate_retrieval import main
        with patch("sys.argv", ["eval", "--variant", "both", "--task", "key"]), \
             patch("pathlib.Path.is_file", return_value=True), \
             patch("evaluate_retrieval.run_evaluation") as run:
            main()
        first, second = run.call_args_list
        self.assertEqual(first.args[0].task, "key")
        self.assertEqual(second.args[0].task, "key")
        self.assertEqual((first.args[2], second.args[2]), ("with_chord_beat", "no_chord_beat"))
        self.assertEqual(first.args[3], second.args[3])

    def test_variant_selection(self):
        self.assertEqual(select_variants({}), ("with_chord_beat",))
        config = {"model_variant": "no_chord_beat"}
        self.assertEqual(select_variants(config), ("no_chord_beat",))
        self.assertEqual(select_variants(config, "both"), ("with_chord_beat", "no_chord_beat"))
        with self.assertRaises(SystemExit):
            select_variants({"model_variant": "unknown"})

    def test_requested_tasks(self):
        for task in ("prompt_ch", "key", "main_caption", "alt_caption"):
            with self.subTest(task=task):
                self.assertEqual(select_task({"retrieval_task": task}), task)
                self.assertEqual(select_task({}, task), task)

    def test_alternate_captions_use_original_field(self):
        rows = [{"location": "x", "main_caption": "main", "alt_caption": "alternate"}]
        with patch("evaluate_retrieval.load", return_value=rows):
            self.assertEqual(caption_metadata(caption_field="alt_caption"),
                             {"x": {"alt_caption_A": "alternate", "alt_caption_B": "alternate"}})
        with patch("evaluate_retrieval.load", return_value=[{"location": "x", "main_caption": "main"}]):
            with self.assertRaisesRegex(ValueError, "Missing alt_caption_A"):
                caption_metadata(caption_field="alt_caption")

    def test_task_selection(self):
        self.assertEqual(select_task({}), "combined")
        config = {"retrieval_task": "bpm"}
        self.assertEqual(select_task(config), "bpm")
        self.assertEqual(select_task(config, "key"), "key")
        with self.assertRaises(SystemExit):
            select_task({"retrieval_task": "unknown"})

    def test_single_caption_split(self):
        with patch("evaluate_retrieval.load", return_value=[{"location": "x", "main_caption": "B"}]) as read:
            self.assertEqual(caption_metadata("B"), {"x": {"main_caption_B": "B"}})
            self.assertEqual(read.call_args.args[0].name, "MusicBench_test_B.json")

    def test_key_relations(self):
        for ref, pred, expected in [
            ("C# major", "Db major", "exact"),
            ("C major", "G major", "fifth"),
            ("C minor", "F minor", "fifth"),
            ("A minor", "C major", "relative"),
            ("C major", "A minor", "relative"),
            ("F major", "F minor", "parallel"),
            ("C major", "G minor", "other"),
            ("C minor", "A major", "other"),
        ]:
            with self.subTest(ref=ref, pred=pred):
                self.assertEqual(key_relation(ref, pred), expected)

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
