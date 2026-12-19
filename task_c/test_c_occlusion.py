"""Regression checks for the local occlusion summary. No model or images required."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from c_occlusion import _select_cases, _summarize, analyze


class OcclusionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        self.out = self.repo / "report"
        for seed in range(3):
            folder = self.repo / f"results/occlusion/seed{seed}"
            folder.mkdir(parents=True)
            sample = []
            for i, truth in enumerate([0, 1, 0, 2]):
                target = 1 if i == 1 and seed == 2 else 0
                outcome = "success" if target == truth else "failure"
                name = f"{outcome}_{i:03d}.png"
                Image.new("RGB", (100, 40), "white").save(folder / name)
                sample.append({
                    "image_id": f"sample{i}", "truth_coarse": truth,
                    "target_coarse_class": target, "outcome": outcome, "figure": name,
                    "threshold": .5, "q_diseased": .6 if target else .25,
                    "probability_before": .55 if target else .75,
                    "occluded_patches": 1, "top_attention_drop": [.27, -.04, .18, .08][i],
                    "random_drop_mean": .08, "random_drop_std": .02,
                    "shuffle_attention_drop": -.01,
                })
            data = {
                "seed": 0, "patch_fraction": .1, "random_repeats": 10,
                "selection": "seeded_health_balanced_class_round_robin",
                "target": "original_gated_prediction_in_taxonomy_coarse_probability_space",
                "records": sample[seed:] + sample[:seed],
            }
            (folder / "occlusion.json").write_text(json.dumps(data), encoding="utf-8")

    def test_join_uses_image_id_and_keeps_model_specific_targets(self):
        result = analyze(self.repo, self.out, demo=True)
        self.assertEqual(len(result["summary"]), 15)
        stats = result["summary"][0]
        self.assertEqual(stats["n"], 4)
        self.assertAlmostEqual(stats["median_delta"], .05)
        self.assertAlmostEqual(stats["mean_delta"], (.19 - .12 + .10) / 4)
        self.assertEqual(stats["positive_fraction"], .5)
        self.assertAlmostEqual(stats["mean_shuffle_drop"], -.01)
        with (self.out / "occlusion_records.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 12)
        for row in rows:
            if row["image_id"] == "sample1":
                self.assertEqual(row["target_changed"], "True")
                self.assertEqual([row[f"target_seed{i}"] for i in range(3)], ["0", "0", "1"])
            else:
                self.assertEqual(row["target_changed"], "False")
        for filename in ("cases.pdf", "occlusion.pdf"):
            self.assertTrue((self.out / "figures" / filename).read_bytes().startswith(b"%PDF"))

    def test_only_selected_panels_required_for_redraw(self):
        for file in (self.repo / "results/occlusion/seed1").glob("*.png"):
            file.unlink()
        r = analyze(self.repo, self.out, demo=True)
        self.assertTrue(r["cases"])
        (self.repo / "results/occlusion/seed0" / r["cases"][0]["figure"]).unlink()
        with self.assertRaisesRegex(ValueError, "Missing selected"):
            analyze(self.repo, self.out, demo=True)

    def test_name_tie_break_and_dedup(self):
        group = [{"outcome": "failure", "image_id": name, "paired_delta": delta}
                 for name, delta in [("b", .4), ("a", .2)]]
        cases = _select_cases(group)
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0]["image_id"], "a")
        self.assertEqual(cases[0]["selection"], "nearest median and minimum")
        self.assertEqual(cases, _select_cases(group[::-1]))

    def test_undefined_empty_subgroup_is_not_zero(self):
        for stats in _summarize([], 0, True):
            self.assertEqual(stats["n"], 0)
            self.assertIsNone(stats["mean_delta"])
            self.assertIsNone(stats["positive_fraction"])

    def test_invalid_record_is_rejected(self):
        source = self.repo / "results/occlusion/seed1/occlusion.json"
        original = json.loads(source.read_text(encoding="utf-8"))
        for key, value in [("occluded_patches", 2), ("outcome", "success"),
                           ("image_id", "other"), ("image_id", "sample0"),
                           ("top_attention_drop", -1), ("threshold", .1)]:
            with self.subTest(key=key):
                obj = json.loads(json.dumps(original))
                obj["records"][0][key] = value
                source.write_text(json.dumps(obj), encoding="utf-8")
                with self.assertRaises(ValueError):
                    analyze(self.repo, self.out, demo=True)

    def test_demo_can_never_enter_formal_summary(self):
        with self.assertRaisesRegex(ValueError, "100 distinct"):
            analyze(self.repo, self.out)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
