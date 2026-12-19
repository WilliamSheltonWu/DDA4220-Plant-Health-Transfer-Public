"""Audit nine native test evaluations and pair by second-stage training seed.

Pass the project root for production or the bootstrap output root with --demo.
CSV scores and differences are fractions. Only the chart rescales them by 100.
The companion runner validates training settings and D's locked checkpoint.
"""

import argparse
import csv
from c_audit import digest as file_sha256
import json
import math
from pathlib import Path
from statistics import mean, stdev

import torch
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from plant_health.datasets.manifest import read_manifest, Taxonomy
from plant_health.datasets.protocol import label_space
from plant_health.training.engine import evaluate_logits


SEEDS = (0, 1, 2)
NAMES = {"global_only": "Global", "mean_local": "Mean", "full": "Full"}
COLORS = {"global_only": "#45566B", "mean_local": "#BE592A", "full": "#117A70"}
CONTRASTS = (("mean_local", "global_only"), ("full", "mean_local"), ("full", "global_only"))
METRICS = ("flat_macro_f1", "macro_f1", "health_macro_f1", "health_auroc",
           "fpr", "fnr", "disease_accuracy_all_positive")
FIELDS = ("owner", "method", "seed", "dataset", "split", "n", "epoch", "threshold",
          *METRICS, "checkpoint_sha256", "metrics_path")
TIME = "seconds_including_validation_and_export"
PEAK = "peak_cuda_bytes_current_process"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, rows, fields=None):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fields or list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _check(ok, where, message):
    if not ok:
        raise ValueError(f"{where}: {message}")


def _audit_scores(folder, metrics, test, taxonomy):
    """Recreate both decoders from stored test logits at the validation threshold."""
    saved = torch.load(folder / "logits.pt", map_location="cpu", weights_only=True)
    logits = saved["logits"]
    _check(saved["image_ids"] == [r["image_id"] for r in test], folder, "logit IDs differ from test")
    _check(logits.shape == (len(test), len(taxonomy.classes)) and torch.isfinite(logits).all(),
           folder, "invalid logit shape or nonfinite value")
    expected, decoded = evaluate_logits(logits, test, "disease", taxonomy, metrics["threshold"])
    for key in METRICS:
        source = "tpr" if key == "fnr" else key
        score = metrics[source]
        _check(0 <= score <= 1 and math.isclose(score, expected[source], rel_tol=0, abs_tol=1e-12),
               folder, f"{source} disagrees with logits")
    with (folder / "per_class.csv").open(encoding="utf-8-sig", newline="") as f:
        per_class = list(csv.DictReader(f))
    _check(len(per_class) == len(expected["per_class"]), folder, "wrong class count")
    for actual, target in zip(per_class, expected["per_class"]):
        _check(int(actual["coarse_id"]) == target["coarse_id"]
               and int(actual["support"]) == target["support"]
               and math.isclose(float(actual["f1"]), target["f1"], abs_tol=1e-12),
               folder, "per-class results disagree with logits")
    with (folder / "predictions.csv").open(encoding="utf-8-sig", newline="") as f:
        predictions = list(csv.DictReader(f))
    _check(len(predictions) == len(test), folder, "wrong prediction count")
    for i, (pred, truth) in enumerate(zip(predictions, test)):
        _check(all(pred[k] == str(truth[k]) for k in
                   ("image_id", "path", "dataset", "class_id", "health", "label_quality")),
               folder, f"prediction row {i} differs from test manifest")
        _check(int(pred["prediction"]) == decoded["prediction"][i]
               and int(pred["predicted_disease_id"]) == decoded["disease_id"][i]
               and math.isclose(float(pred["q_diseased"]), float(decoded["q"][i]), abs_tol=1e-6),
               folder, f"prediction row {i} disagrees with logits")


def _read_run(repo, method, seed, demo, test, taxonomy, release):
    run = repo / "runs" / f"{method}_seed{seed}"
    folder = repo / "runs/eval" / run.name / "plantwild"
    path = folder / "metrics.json"
    m = _read(path)
    summary = _read(run / "summary.json")
    calibration = _read(run / "calibration.json")
    cost = _read(run / "training_cost.json")
    purpose = "fixture" if demo else "production"
    checks = {
        "schema_version": 2, "stage": "disease", "split": "test", "experiment": method,
        "seed": seed, "protocol_id": "dda4220-v2", "purpose": purpose,
        "data_release_id": release, "label_space": label_space(taxonomy),
        "n_images": len(test), "n_classification": len(test), "n_health": len(test),
        "supported_coarse_labels": list(range(len(taxonomy.diseased)+1)),
        "n_unmatched": 0, "n_uncertain": 0, "loss_kind": "hierarchical",
        "threshold": calibration["threshold"],
    }
    for key, expected in checks.items():
        _check(m[key] == expected, path, f"unexpected {key} (expected {expected})")
    _check(json.loads(m["taxonomy"]) == taxonomy.classes, path, "taxonomy mismatch")
    _check(calibration["split"] == "val" and calibration["rule"] == "validation_binary_macro_f1",
           run, "invalid calibration source")
    _check(summary["protocol"]["purpose"] == purpose and
           1 <= summary["best_epoch"] <= summary["epochs_completed"], run, "invalid training summary")
    _check((m["device"] == "cpu") if demo else m["device"].startswith("cuda"),
           path, "wrong evaluation device")
    # Bootstrap records paths relative to the source checkout, even for external fixtures.
    manifest = Path("manifests/plantwild.csv") if demo else Path("data/manifests/plantwild.csv")
    for actual, expected in ((m["manifest"], manifest), (m["evaluation_manifest"], manifest),
                             (m["checkpoint"], Path("runs") / run.name / "best.pt")):
        matches = Path(actual).parts[-len(expected.parts):] == expected.parts if demo else Path(actual) == expected
        _check(matches, path, f"unexpected path {actual}")
    _audit_scores(folder, m, test, taxonomy)
    digest = file_sha256(run / "best.pt")
    params = cost["parameters"]
    _check(0 < params["trainable"] <= params["total"] and 0 < cost[TIME] < math.inf
           and (cost[PEAK] is None if demo else cost[PEAK] > 0), run, "invalid training cost")
    row = {
        "owner": "C", "method": method, "seed": seed,
        "dataset": "synthetic_fixture" if demo else "plantwild", "split": "test",
        "n": m["n_images"], "epoch": summary["best_epoch"], "threshold": m["threshold"],
        **{key: 1 - m["tpr"] if key == "fnr" else m[key] for key in METRICS},
        "checkpoint_sha256": digest, "metrics_path": path.relative_to(repo).as_posix(),
        "trainable": params["trainable"], "total": params["total"],
        TIME: cost[TIME], PEAK: cost[PEAK], "demo": demo,
    }
    controls = {k: m[k] for k in ("evaluation_manifest", "species_base", "species_mapping",
                                   "disease_weight", "preprocess", "precision")}
    return row, controls


def _pair(rows):
    index = {(r["method"], r["seed"]): r for r in rows}
    if len(rows) != 9 or set(index) != {(method, seed) for method in NAMES for seed in SEEDS}:
        raise ValueError("Expected one run for every method and seed 0, 1, 2")
    pairs = []
    for method, ref in CONTRASTS:
        for metric in METRICS:
            values = [index[method, s][metric] - index[ref, s][metric] for s in SEEDS]
            pairs.append({
                "method": method, "reference": ref, "metric": metric,
                **{f"seed{s}": values[s] for s in SEEDS},
                "mean": mean(values), "sample_sd": stdev(values), "demo": rows[0]["demo"],
            })
    return pairs


def _plot(rows, pairs, path, demo):
    """One marker per seed, plus a dark line spanning the mean ± one sample SD."""
    ink = "#192C3C"
    fig = Figure(figsize=(5.5, 3.86), facecolor="white")
    headline = "SYNTHETIC DEMO   /   4 random images" if demo else "PlantWild   /   3,519 test images"
    fig.text(.02, .94, headline, fontsize=10, weight="bold", color="#A13224" if demo else ink)
    markers = ("o", "s", "^")
    for seed, marker in enumerate(markers):
        x = .625 + .125 * seed
        fig.add_artist(Line2D(
            [x], [.95], color=ink, marker=marker, ms=4, transform=fig.transFigure))
        fig.text(x + .016, .94, f"Seed {seed}", fontsize=8, color=ink)
    scores = {(r["method"], r["seed"]): 100*r["flat_macro_f1"] for r in rows}
    absolute = [(label, method, [scores[method, s] for s in SEEDS]) for method, label in NAMES.items()]
    paired = [(NAMES[p["method"]] + " − " + NAMES[p["reference"]], p["method"],
               [100*p[f"seed{s}"] for s in SEEDS]) for p in pairs if p["metric"] == "flat_macro_f1"]
    for panel, (heading, series) in enumerate((("Flat macro-F1 (%)", absolute),
                                                ("Paired change (pp)", paired))):
        y0 = .575 - panel * .40
        fig.text(.02, y0+.278, heading, fontsize=9.5, color=ink, weight="bold")
        fig.text(.98, y0+.278, "Mean ± SD", ha="right", fontsize=8.5, color=ink, weight="bold")
        ax = fig.add_axes([.232, y0, .515, .25])
        ax.set_ylim(-.48, 2.48)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis="x", labelsize=8, colors="#45566B", length=0)
        ax.grid(axis="x", color="#E1E6EB", linewidth=.65)
        ax.spines[:].set_visible(False)
        limits = [0] if panel else []
        for i, (label, method, values) in enumerate(series):
            y = 2 - i
            mu, sd = mean(values), stdev(values)
            limits.extend([*values, mu-sd, mu+sd])
            color = COLORS[method]
            ax.text(-.035, y, label, transform=ax.get_yaxis_transform(), ha="right",
                    va="center", color=color, fontsize=8.5, weight="bold")
            value = f"{mu:+.2f}" if panel and mu else f"{mu:.2f}"
            ax.text(1.45, y, f"{value} ± {sd:.2f}", transform=ax.get_yaxis_transform(),
                    ha="right", va="center", color=ink, fontsize=8.5)
            ax.errorbar(mu, y-.30, xerr=sd, fmt="|", color=ink, ms=5, mew=1.4,
                        elinewidth=1, capsize=1.6, zorder=3)
            for seed, v in enumerate(values):
                ax.plot(v, y+.30-.19*seed, marker=markers[seed], color=color,
                        ms=4.4, mec="white", mew=.55, zorder=4)
        lo, hi = min(limits), max(limits)
        pad = max(.25, (hi-lo)*.08)
        ax.set_xlim(lo-pad, hi+pad)
        if panel:
            ax.axvline(0, color="#617283", lw=1)
    fig.text(.02, .047, "Whiskers show ±1 sample SD across three seeds.  pp = percentage points.",
             color="#45566B", fontsize=8)
    with rc_context({"pdf.fonttype": 42}):
        fig.savefig(path, metadata={"Title": headline, "CreationDate": None})


def analyze(repo: Path, out: Path, demo=False):
    """Validate all nine runs before writing any output to the specified directory."""
    repo, out = Path(repo), Path(out)
    data = repo if demo else repo / "data"
    test = read_manifest(data / "manifests/plantwild.csv", split="test")
    taxonomy = Taxonomy.load(data / "metadata/plantwild_taxonomy.json")
    release = _read(data / "metadata/data_release.json")["release_id"]
    n = 4 if demo else 3519
    _check(len(test) == len({r["image_id"] for r in test}) == n, data, "invalid test size or IDs")
    _check((len(taxonomy.classes), len(taxonomy.healthy)) == ((4, 2) if demo else (89, 30)),
           data, "wrong taxonomy for this mode")
    rows, common = [], None
    for method in NAMES:
        for seed in SEEDS:
            row, controls = _read_run(repo, method, seed, demo, test, taxonomy, release)
            if common is None:
                common = controls
            for key in common:
                _check(controls[key] == common[key], row["metrics_path"], f"unmatched {key}")
            rows.append(row)
    pairs = _pair(rows)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    _plot(rows, pairs, out / "figures/ablation.pdf", demo)
    _write(out / "results.csv", rows, FIELDS)
    _write(out / "local_ablation.csv", rows)
    _write(out / "paired_deltas.csv", pairs)
    return rows, pairs


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--demo", action="store_true")
    args = cli.parse_args()
    analyze(args.repo, args.out, args.demo)
