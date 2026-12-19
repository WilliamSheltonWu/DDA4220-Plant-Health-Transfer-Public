# DDA4220 · Plant Health Transfer

Final code for the global–local fusion and occlusion experiments in the DDA4220 plant health project. The model adapts a species-trained DINOv2 ViT-S/14 encoder with LoRA. Its disease head predicts 89 original classes. Evaluation merges 30 healthy classes into one, giving 60 labels.

| Configuration | Input to the classifier | Seeds |
| --- | --- | --- |
| Global only | CLS token | 0, 1, 2 |
| Mean local | CLS and the mean patch embedding | 0, 1, 2 |
| Full | CLS and a CLS-guided pool of locally refined patches | 0, 1, 2 |


## Run a prediction

Use Python 3.10–3.12 and the Torch build appropriate for the machine. Run these commands in the repository root.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -c requirements-tested.txt -e .
```

Place the released model files in the paths expected by the selected configuration. Then run the prediction command below. Each disease checkpoint can be used independently. The Full model also returns attention scores over a 16 × 16 patch grid.

## What is included

- `src/plant_health/` contains the encoder, heads, training, prediction, evaluation, and dataset preparation code.
- `configs/` and `plans/final/` contain the project configurations and the nine locked experiment plans. The selected disease loss weight is 1.0.
- [Task C](task_c/README.md) contains the experiment runner, model checks, paired comparisons, occlusion analysis, plotting and packaging code. Its CPU demo can run without the original dataset.
- `tests/` contains the upstream tests. Some require the original PlantWild metadata.
- The release contains the nine original selected disease checkpoints and a merged species base with per-class validation statistics removed. Its parameters are unchanged.


