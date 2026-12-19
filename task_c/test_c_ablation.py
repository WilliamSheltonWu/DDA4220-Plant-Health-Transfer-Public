"""Unit contrasts plus a small integration test using the upstream CPU bootstrap."""

from contextlib import contextmanager
import os
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from plant_health.config import read_config
from plant_health.evaluation.evaluate import evaluate
from plant_health.experiments.bootstrap import bootstrap
from plant_health.paths import ROOT
from plant_health.training.train import train

from c_ablation import _pair, analyze, METRICS, NAMES, SEEDS


@contextmanager
def chdir(folder):
    old = Path.cwd()
    try:
        os.chdir(folder)
        yield
    finally:
        os.chdir(old)


class PairedDeltas(unittest.TestCase):
    def setUp(self):
        self.rows = []
        values = {"global_only": (.4, .3, .5), "mean_local": (.5, .5, .4), "full": (.4, .8, .2)}
        for method in values:
            for seed in reversed(SEEDS):
                self.rows.append({"method": method, "seed": seed, "demo": True,
                                  **{key: values[method][seed] for key in METRICS}})

    def test_order_sign_and_sample_sd(self):
        pairs = _pair(self.rows)
        self.assertEqual(len(pairs), 21)
        primary = [p for p in pairs if p["metric"] == "flat_macro_f1"]
        self.assertEqual([(p["method"], p["reference"]) for p in primary],
                         [("mean_local", "global_only"), ("full", "mean_local"),
                          ("full", "global_only")])
        for row, expected in zip(primary, ((.1, .2, -.1), (-.1, .3, -.2), (0, .5, -.3))):
            for seed in SEEDS:
                self.assertAlmostEqual(row[f"seed{seed}"], expected[seed])
            mu = sum(expected) / 3
            self.assertAlmostEqual(row["mean"], mu)
            self.assertAlmostEqual(row["sample_sd"], math.sqrt(sum((x-mu)**2 for x in expected)/2))

    def test_duplicate_or_missing_seed(self):
        for bad in (self.rows[:-1], self.rows[:-1] + [self.rows[0]]):
            with self.assertRaisesRegex(ValueError, "one run"):
                _pair(bad)


class NativeFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cls.root = Path(temp.name).resolve()
        with chdir(ROOT):
            bootstrap(cls.root)
            for method in NAMES:
                for seed in SEEDS:
                    cfg = read_config(cls.root / "configs" / f"{method}.yaml")
                    cfg["seed"] = seed
                    run = train(cfg)
                    evaluate(run / "best.pt", cfg["data"]["manifest"], cfg["data"]["root"],
                             output=cls.root / "runs/eval" / run.name / "plantwild", device="cpu")
        cls.folder = cls.root / "runs/eval/global_only_seed0/plantwild"

    def test_outputs(self):
        out = self.root / "charts"
        rows, pairs = analyze(self.root, out, demo=True)
        self.assertEqual((len(rows), len(pairs)), (9, 21))
        header = ("owner,method,seed,dataset,split,n,epoch,threshold,flat_macro_f1,macro_f1,"
                  "health_macro_f1,health_auroc,fpr,fnr,disease_accuracy_all_positive,"
                  "checkpoint_sha256,metrics_path")
        self.assertEqual((out / "results.csv").read_text().splitlines()[0], header)
        with (out / "local_ablation.csv").open(newline="") as f:
            local = list(csv.DictReader(f))
        self.assertEqual(len(local), 9)
        for r in local:
            self.assertEqual(r["dataset"], "synthetic_fixture")
            self.assertEqual(r["peak_cuda_bytes_current_process"], "")
            self.assertGreater(int(r["trainable"]), 0)
            self.assertEqual(len(r["checkpoint_sha256"]), 64)
            metrics = json.loads((self.root / r["metrics_path"]).read_text())
            self.assertAlmostEqual(float(r["fnr"]), 1 - metrics["tpr"])
        self.assertEqual(len((out / "paired_deltas.csv").read_text().splitlines()), 22)
        self.assertTrue((out / "figures/ablation.pdf").read_bytes().startswith(b"%PDF"))

    def test_reject_contamination(self):
        path = self.folder / "metrics.json"
        original = path.read_text()
        for key, value in (("purpose", "production"), ("split", "val"), ("seed", 1),
                           ("threshold", -1), ("flat_macro_f1", -1), ("disease_weight", 99)):
            with self.subTest(key=key):
                try:
                    path.write_text(json.dumps({**json.loads(original), key: value}))
                    with self.assertRaisesRegex(ValueError, key):
                        analyze(self.root, self.root / "invalid", demo=True)
                finally:
                    path.write_text(original)
        self.assertFalse((self.root / "invalid").exists())

    def test_reject_wrong_logit_id(self):
        path = self.folder / "logits.pt"
        self.addCleanup(path.write_bytes, path.read_bytes())
        saved = torch.load(path, map_location="cpu", weights_only=True)
        saved["image_ids"].reverse()
        torch.save(saved, path)
        with self.assertRaisesRegex(ValueError, "logit IDs"):
            analyze(self.root, self.root / "invalid", demo=True)

    def test_reject_wrong_image(self):
        path = self.folder / "predictions.csv"
        original = path.read_bytes()
        self.addCleanup(path.write_bytes, original)
        path.write_bytes(original.replace(b"plantwild/", b"other/", 1))
        with self.assertRaisesRegex(ValueError, "prediction row"):
            analyze(self.root, self.root / "invalid", demo=True)


if __name__ == "__main__":
    unittest.main()
