# Global–local fusion and occlusion

The Python files in this directory are the scripts used for the final experiments. The two shell launchers resolve paths relative to their own location and accept `PLANT_ROOT` for an external training checkout. The TeX files are method and report templates.

## Checks without the original dataset

Use the project environment described in the root README. From the repository root run

```bash
source scripts/env.sh
.venv/bin/python -m unittest discover -s task_c -v
.venv/bin/python task_c/c_demo.py tmp/c_demo
```

Use a fresh destination for each demo. The demo creates synthetic fixtures locally to exercise training, evaluation, pairing, and occlusion.

## Original experiment workflow

The production workflow intentionally verifies the original team Git revision and checksums. For a full audit, use a clean team checkout at `77894da9dfa475014827d0382c8857bc991ff5dd` with an environment installed there. Set `PLANT_ROOT` to that checkout. Copy the nine YAML files from `plans/final/` into its corresponding directory.

Restore the approved PlantWild release, manifests, metadata, the original species base and merge report, the validation decision in `decisions/lambda.json`, and the complete winning `runs/full_seed0/` with its calibration, history and summary. These private inputs are required by the training guards. The distributed species export omits its validation statistics and has a different file digest. Use the original species export for the locked audit.

From this repository root, with the team environment active and the original data available, prepare the architecture drawing and launch the queue on the CUDA node.

```bash
export PLANT_ROOT=/path/to/original/team/checkout
export PYTHONPATH="$PLANT_ROOT/src"
"$PLANT_ROOT/.venv/bin/python" task_c/c_verify_head.py --taxonomy "$PLANT_ROOT/data/metadata/plantwild_taxonomy.json" --out task_c/evidence/head_checks.json
"$PLANT_ROOT/.venv/bin/python" task_c/c_figure.py task_c/evidence/head_checks.json task_c/figures
bash task_c/run_queue.sh
```

The runner reuses the selected Full seed 0 model, trains the other eight configurations, evaluates nine checkpoints, and masks 26 of 256 patches on the same 100 images for each Full seed. The random baseline uses ten equal-area masks per image. Run `bash task_c/pack_queue.sh` after the queue starts to prepare separate Full evaluation bundles as they become available. These bundles and training outputs stay local.

## Main-result comparisons

See the [main results](../docs/main_results.md) for the reported Basic/Enhanced and Direct/Adapted comparisons. Basic Mean uses CE, random sampling and LoRA LR 2e-5; it is distinct from Task C's Mean Local control, which keeps Full's loss, sampler and LoRA LR fixed.
