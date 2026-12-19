"""Summarize the paired Full occlusion experiment from the three native runs.

Run after plant-analyze occlusion. All CSV values use probability units. The
figure axes show percentage points. Each model seed has a separate denominator.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure


def _summarize(rows, seed, demo):
    """Never treat random masks or repeated image IDs across seeds as replicates."""
    groups = {
        "all": rows,
        "healthy": [r for r in rows if r["truth_coarse"] == 0],
        "diseased": [r for r in rows if r["truth_coarse"] != 0],
        "success": [r for r in rows if r["outcome"] == "success"],
        "failure": [r for r in rows if r["outcome"] == "failure"],
    }
    for name, group in groups.items():
        delta = [r["paired_delta"] for r in group]
        yield {
            "model_seed": seed, "group": name, "n": len(group),
            "mean_top_drop": mean(r["top_attention_drop"] for r in group) if group else None,
            "mean_random_drop": mean(r["random_drop_mean"] for r in group) if group else None,
            "mean_shuffle_drop": mean(r["shuffle_attention_drop"] for r in group) if group else None,
            "mean_delta": mean(delta) if group else None,
            "median_delta": median(delta) if group else None,
            "positive_fraction": mean(d > 0 for d in delta) if group else None,
            "demo": demo,
        }


def _select_cases(seed0):
    """Use a deterministic ID tie break. A shared minimum and median get one row."""
    selected = {}
    for outcome in ("success", "failure"):
        rows = [r for r in seed0 if r["outcome"] == outcome]
        if not rows:
            continue
        center = median(r["paired_delta"] for r in rows)
        for rule, value in (("nearest median", center),
                            ("minimum", min(r["paired_delta"] for r in rows))):
            distance = min(abs(r["paired_delta"] - value) for r in rows)
            # Binary rounding can split the middle pair of an even-sized group.
            tied = [r for r in rows if abs(r["paired_delta"] - value) <= distance + 1e-14]
            row = min(tied, key=lambda r: r["image_id"])
            key = row["image_id"]
            if key in selected:
                selected[key]["selection"] += " and " + rule
            else:
                selected[key] = {**row, "selection": rule}
    return list(selected.values())


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _cohort(repo):
    """Reproduce the team's native case sampling before looking at predictions."""
    from plant_health.datasets.manifest import Taxonomy, read_manifest
    from plant_health.evaluation.occlusion import select_case_indices

    path = repo / "data/manifests/plantwild.csv"
    test = read_manifest(path, split="test")
    tax = Taxonomy.load(repo / "data/metadata/plantwild_taxonomy.json")
    if (len(test) != 3519 or len({r["image_id"] for r in test}) != 3519
            or len(tax.classes) != 89 or len(tax.healthy) != 30):
        raise ValueError("Expected the normal PlantWild test split and 89-to-60 label map")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    chosen = select_case_indices(test, 100, seed=0)
    rows = []
    for order, i in enumerate(chosen, start=1):
        r = test[i]
        raw = r["class_id"]
        if tax.state(raw) != r["health"] or tax.host(raw) != r["host"]:
            raise ValueError(f"Manifest disagrees with taxonomy for {r['image_id']}")
        rows.append({"order": order, "selection_seed": 0, "test_index": i,
                     "image_id": r["image_id"], "host": r["host"], "health": r["health"],
                     "class_id": raw, "class_name": tax.classes[raw]["name"],
                     "truth_coarse": tax.coarse(raw), "manifest_sha256": digest})
    if len(rows) != 100 or sum(r["health"] for r in rows) != 50:
        raise ValueError("Expected 50 healthy and 50 diseased verified test images")
    return rows


def write_cohort(repo: Path, out: Path):
    rows = _cohort(Path(repo))
    Path(out).mkdir(parents=True, exist_ok=True)
    _write_csv(Path(out) / "occlusion_cohort.csv", rows)
    return rows


def _check_evaluation(repo, seed, rows):
    """The native JSON has no model seed. Match the fixed targets to Full test outputs."""
    cohort = {r["image_id"]: r["truth_coarse"] for r in _cohort(repo)}
    if cohort != {r["image_id"]: r["truth_coarse"] for r in rows}:
        raise ValueError(f"Seed {seed}: sample or labels differ from the fixed cohort")
    folder = repo / "runs" / "eval" / f"full_seed{seed}" / "plantwild"
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    expected = {"seed": seed, "experiment": "full", "purpose": "production",
                "split": "test", "n_images": 3519}
    if (any(metrics.get(k) != v for k, v in expected.items())
            or metrics["label_space"]["coarse_classes"] != 60):
        raise ValueError(f"{folder}: expected a Full test run on the normal split")
    with (folder / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        by_id = {r["image_id"]: r for r in csv.DictReader(stream)}
    if len(by_id) != 3519:
        raise ValueError(f"{folder}: expected 3519 distinct predictions")
    for r in rows:
        pred = by_id.get(r["image_id"])
        if (pred is None or int(pred["prediction"]) != r["target_coarse_class"]
                or int(pred["health"]) != int(r["truth_coarse"] != 0)
                or metrics["threshold"] != r["threshold"]
                or not abs(float(pred["q_diseased"]) - r["q_diseased"]) <= 1e-4):
            raise ValueError(f"{folder}: check the original prediction for {r['image_id']}")


def _load(repo, seed, demo):
    folder = repo / "results" / "occlusion" / f"seed{seed}"
    source = folder / "occlusion.json"
    obj = json.loads(source.read_text(encoding="utf-8"))
    settings = {"seed": 0, "patch_fraction": 0.1, "random_repeats": 10,
                "selection": "seeded_health_balanced_class_round_robin",
                "target": "original_gated_prediction_in_taxonomy_coarse_probability_space"}
    if any(obj.get(k) != v for k, v in settings.items()):
        raise ValueError(f"{source}: unexpected sampling, target or mask settings")
    records = obj["records"]
    n, k, classes = (4, 1, 3) if demo else (100, 26, 60)
    if len(records) != n or len({row["image_id"] for row in records}) != n:
        raise ValueError(f"{source}: expected {n} distinct images")
    rows = []
    for r in records:
        true, pred = r["truth_coarse"], r["target_coarse_class"]
        before, q, tau = r["probability_before"], r["q_diseased"], r["threshold"]
        drops = [r["top_attention_drop"], r["random_drop_mean"], r["shuffle_attention_drop"]]
        if (r["occluded_patches"] != k or not 0 <= true < classes or not 0 <= pred < classes
                or r["outcome"] != ("success" if true == pred else "failure")
                or not 0 <= before <= 1 or not 0 <= q <= 1 or not 0 <= tau <= 1.000001
                or (pred > 0) != (q >= tau)
                or (pred == 0 and abs(1 - q - before) > 1e-5)
                or (pred > 0 and before > q + 1e-5)
                or any(not -1e-6 <= before - drop <= 1.000001 for drop in drops)):
            raise ValueError(f"{source}: invalid mask, label or probability for {r['image_id']}")
        name = r["figure"]
        if Path(name).name != name or Path(name).suffix != ".png":
            raise ValueError(f"{source}: invalid native panel name for {r['image_id']}")
        rows.append({**r, "model_seed": seed, "paired_delta": drops[0] - drops[1],
                     "source": source.relative_to(repo).as_posix(), "demo": demo})
    if not demo:
        _check_evaluation(repo, seed, rows)
    return rows


_NAVY = "#15283B"
_TEAL = "#117A70"
_RUST = "#BE592A"
_GREY = "#45566B"


def _distribution(summary, records, path, demo):
    """One dot for each unique image within each model, aligned by image ID."""
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(8.3, 3.2), facecolor="white")
    fig.text(.015, .91, "Top-attention versus random masking", color=_NAVY,
             fontsize=14, weight="bold")
    if demo:
        fig.text(.985, .91, "SYNTHETIC DEMO", color=_RUST, fontsize=11, weight="bold", ha="right")
    all_rows = [s for s in summary if s["group"] == "all"]
    n = all_rows[0]["n"]
    fig.text(.015, .814, f"Same {n} images per row. Positive values indicate a larger target "
             "probability drop under top masking.", fontsize=10.3, color=_GREY)
    ax = fig.add_axes([.105, .24, .506, .48])
    ax.spines[:].set_visible(False)
    ax.axvline(0, color=_GREY, lw=.95)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis="x", color="#DDE4E8", lw=.7)
    ax.set_axisbelow(True)
    ax.set_yticks([2, 1, 0], ["Seed 0", "Seed 1", "Seed 2"])
    ax.set_ylim(-.55, 2.55)
    ax.tick_params(length=0, pad=6, labelsize=10.5, colors=_NAVY)
    ax.set_xlabel("Top drop − mean random drop (percentage points)", fontsize=10.2,
                  color=_NAVY, labelpad=6)
    cols = [.697, .82, .952]
    for x, text in zip(cols, ["Mean", "Median", "Δ > 0"]):
        fig.text(x, .699, text, ha="center", weight="bold", color=_GREY, fontsize=10.5)
    offsets = np.random.default_rng(0).uniform(-.28, .28, n)
    for stats in all_rows:
        seed = stats["model_seed"]
        rows = sorted((r for r in records if r["model_seed"] == seed), key=lambda r: r["image_id"])
        ax.scatter([r["paired_delta"] * 100 for r in rows], 2 - seed + offsets,
                   s=32 if demo else 13, alpha=.9 if demo else .62, linewidths=0,
                   c=[_TEAL if r["outcome"] == "success" else _RUST for r in rows])
        values = [f"{stats['mean_delta'] * 100:+.2f}",
                  f"{stats['median_delta'] * 100:+.2f}", f"{stats['positive_fraction']:.0%}"]
        for x, text in zip(cols, values):
            fig.text(x, .24 + .48 * (2.55 - seed) / 3.1, text, color=_NAVY,
                     fontsize=11.5, ha="center", va="center")
    fig.text(.65, .075, "●  Correct", color=_TEAL, fontsize=10.2)
    fig.text(.825, .075, "●  Incorrect", color=_RUST, fontsize=10.2)
    fig.savefig(path, metadata={"CreationDate": None})


def _panels(folder, cases, path, demo):
    """Embed the native three-view PNGs unchanged, with signed paired comparisons."""
    from matplotlib.image import imread
    from matplotlib.lines import Line2D
    from textwrap import wrap

    height = .9 + 2.44 * len(cases)
    fig = Figure(figsize=(8.3, height), facecolor="white")

    def label(x, y, content, color=_NAVY, weight="normal", size=10.5, ha="left"):
        fig.text(x, 1 - y / height, content, ha=ha, va="top", fontsize=size,
                 color=color, weight=weight, parse_math=False)

    label(.015, .08, "Full model, seed 0   /   Occlusion cases", weight="bold", size=14)
    if demo:
        label(.985, .08, "SYNTHETIC DEMO", _RUST, "bold", 11, "right")
    mask = "1 of 4" if demo else "26 of 256"
    label(.015, .40, f"Each mask covers {mask} patches. The comparison uses 10 equal-area random masks.", _GREY)
    label(.015, .61, "Drops refer to the original gated class. Δ is the top drop minus the mean random drop.", _GREY)
    for i, r in enumerate(cases):
        y = .9 + 2.44 * i
        fig.add_artist(Line2D([.015, .985], [1 - y/height] * 2, transform=fig.transFigure,
                              color="#DDE4E8", lw=.9))
        ax = fig.add_axes([.333, 1 - (y + 2.32) / height, .665, 2.21 / height])
        ax.imshow(imread(folder / r["figure"]), interpolation="none")
        ax.set_axis_off()
        ok = r["outcome"] == "success"
        color = _TEAL if ok else _RUST
        label(.015, y + .11, "Correct" if ok else "Incorrect", color, "bold", 12)
        label(.015, y + .34, r["selection"].capitalize() + " Δ", weight="bold", size=10.5)
        image_id = "\n".join(wrap(r["image_id"], width=30))
        label(.015, y + .57, image_id, _GREY, size=8.5 if image_id.count("\n") > 1 else 9)
        label(.015, y + 1.00, f"True {r['truth_coarse']}     Predicted {r['target_coarse_class']}")
        label(.015, y + 1.21, f"q = {r['q_diseased']:.3f}     τ = {r['threshold']:.3f}", _GREY)
        for j, (title, key) in enumerate([("Top drop", "top_attention_drop"),
                                          ("Random drop", "random_drop_mean"),
                                          ("Paired Δ", "paired_delta")]):
            weight = "bold" if j == 2 else "normal"
            label(.015, y + 1.62 + j * .23, title, weight=weight)
            label(.308, y + 1.62 + j * .23, f"{r[key] * 100:+.2f} pp", weight=weight, ha="right")
    fig.savefig(path, metadata={"CreationDate": None})


def analyze(repo: Path, out: Path, demo=False):
    """Validate Full runs, compare masking policies within each image, and draw figures."""
    repo, out = Path(repo), Path(out)
    runs = [_load(repo, seed, demo) for seed in range(3)]
    truths = [{r["image_id"]: r["truth_coarse"] for r in rows} for rows in runs]
    if not truths[0] == truths[1] == truths[2]:
        raise ValueError("Full seeds must use the same image IDs with identical ground truth")
    targets = [{r["image_id"]: r["target_coarse_class"] for r in rows} for rows in runs]
    records = []
    for rows in runs:
        for row in rows:
            other = {f"target_seed{s}": t[row["image_id"]] for s, t in enumerate(targets)}
            records.append({**row, **other, "target_changed": len(set(other.values())) > 1})
    summary = [s for i, rows in enumerate(runs) for s in _summarize(rows, i, demo)]
    cases = _select_cases([r for r in records if r["model_seed"] == 0])
    for case in cases:
        panel = repo / "results/occlusion/seed0" / case["figure"]
        if not panel.is_file():
            raise ValueError(f"Missing selected case panel {panel}")
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "occlusion_records.csv", records)
    _write_csv(out / "occlusion_summary.csv", summary)
    _write_csv(out / "occlusion_cases.csv", cases)
    with rc_context({"pdf.fonttype": 42}):
        _distribution(summary, records, figures / "occlusion.pdf", demo)
        _panels(repo / "results/occlusion/seed0", cases, figures / "cases.pdf", demo)
    return {"summary": summary, "cases": cases, "records": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="Four-image synthetic fixture only")
    mode.add_argument("--cohort", action="store_true", help="Export fixed IDs before evaluation")
    args = parser.parse_args()
    if args.cohort:
        write_cohort(args.repo, args.out)
    else:
        analyze(args.repo, args.out, args.demo)
