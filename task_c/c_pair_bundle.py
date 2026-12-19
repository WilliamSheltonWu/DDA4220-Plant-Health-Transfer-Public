"""Verify a completed CUDA Full run and prepare a small pairing archive for B and D."""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import torch
from sklearn.metrics import f1_score
from plant_health.datasets.manifest import Taxonomy, read_manifest
from plant_health.evaluation.metrics import decode
from plant_health.paths import ROOT
from c_ablation import FIELDS, _read_run, _write
from c_audit import DECISION, MANIFEST, TAXONOMY, digest, read, require
from c_run import EVAL, OUT, PLAN, RECORDS, check_lock, validate_selected


def bundle(seed):
    os.chdir(ROOT)
    tag = f"full_seed{seed}"
    run = Path("runs") / tag
    ev = Path("runs/eval") / tag / "plantwild"
    lock = read(OUT / "lock.json")
    cfg = check_lock(lock["winner_sha256"])["full", seed]
    ck = validate_selected(run, cfg, expected_sha=read(ev / "c_checkpoint.json")["sha256"])
    tax = Taxonomy.load(TAXONOMY)
    test = read_manifest(MANIFEST, "test")
    require(len({r["image_id"] for r in test}) == len(test) == 3519, "Invalid test set")
    release = read("data/metadata/data_release.json")["release_id"]
    row, controls = _read_run(ROOT, "full", seed, False, test, tax, release)
    require(controls["disease_weight"] == cfg["loss"]["disease_weight"] and
            controls["precision"] == "float32" and row["checkpoint_sha256"] == ck,
            "Evaluation and lock differ")
    pred = decode(torch.load(ev / "logits.pt", map_location="cpu", weights_only=True)["logits"],
                  tax, row["threshold"])
    truth = [tax.coarse(r["class_id"]) for r in test]
    with (ev / "predictions.csv").open(encoding="utf-8-sig", newline="") as src:
        q = {r["image_id"]: r["q_diseased"] for r in csv.DictReader(src)}
    for k, field in (("flat_prediction", "flat_macro_f1"), ("prediction", "macro_f1")):
        score = f1_score(truth, pred[k], labels=range(60), average="macro", zero_division=0)
        require(math.isclose(row[field], score, rel_tol=0, abs_tol=1e-12), field)
    receipt = OUT / "handoffs" / f"{tag}.SHA256SUMS"
    native = receipt.with_suffix(".zip")
    require(digest(native) == native.with_suffix(".zip.sha256").read_text().split()[0],
            "Native ZIP digest mismatch")
    paths = [run / p for p in RECORDS] + [ev / p for p in EVAL]
    paths += [PLAN / f"{tag}.yaml", OUT / "lock.json", DECISION]
    with ZipFile(native) as z:
        files = {str(p): z.read(str(p)) for p in paths}
        stamp = z.getinfo(str(ev / "metrics.json")).date_time
        require(all(files[str(p)] == p.read_bytes() for p in paths), "Changed run files")
    files[str(run / "best.pt.sha256")] = f"{ck}  best.pt\n".encode()
    dest = OUT / "for_BD"
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as wd:
        tmp = Path(wd)
        _write(tmp / "results.csv", [row], FIELDS)
        _write(tmp / "predictions.csv", [
            dict(image_id=r["image_id"], truth_coarse=truth[i],
                 flat_prediction=int(pred["flat_prediction"][i]),
                 gated_prediction=int(pred["prediction"][i]), q_diseased=q[r["image_id"]])
            for i, r in enumerate(test)])
        files[str(dest / f"{tag}_results.csv")] = (tmp / "results.csv").read_bytes()
        files[str(dest / f"{tag}_predictions.csv")] = (tmp / "predictions.csv").read_bytes()
        files[str(dest / f"{tag}.SHA256SUMS")] = "".join(
            f"{hashlib.sha256(data).hexdigest()}  {key}\n"
            for key, data in sorted(files.items())).encode()
        archive = tmp / f"{tag}.zip"
        with ZipFile(archive, "w") as z:
            for key, data in sorted(files.items()):
                z.writestr(ZipInfo(key, stamp), data, compress_type=ZIP_DEFLATED)
        with ZipFile(archive) as z:
            require(z.testzip() is None and all(z.read(k) == v for k, v in files.items()),
                    "Corrupt pairing archive")
        target = dest / archive.name
        sha = digest(archive)
        require(not target.exists() or digest(target) == sha, f"Preserving {target}")
        if not target.exists():
            archive.rename(target)
        sidecar = tmp / f"{tag}.zip.sha256"
        sidecar.write_text(f"{sha}  {target.name}\n")
        sidecar.replace(dest / sidecar.name)
    print(tag, row["n"], row["flat_macro_f1"], row["macro_f1"], sha, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=(0, 1, 2))
    bundle(parser.parse_args().seed)
