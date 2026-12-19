"""Offline Task C contract checks. Synthetic inputs, no trained weights or scores."""
import argparse
from hashlib import sha256
from pathlib import Path

import torch
from torch.nn import functional as F

import plant_health
from plant_health.config import read_config, write_json
from plant_health.datasets.manifest import Taxonomy
from plant_health.evaluation.metrics import decode
from plant_health.evaluation.occlusion import mask_patches
from plant_health.models.heads import GlobalLocalHead
from plant_health.models.model import PlantHealthModel, parameter_counts
from plant_health.paths import ROOT
from plant_health.training.losses import DiseaseLoss, coarse_logits
from plant_health.training.runtime import parameter_groups


CONFIG = ROOT / "configs" / "disease.yaml"
TREATMENTS = {"global_only": "global", "mean_local": "mean", "full": "guided"}


def check(ok, message):
    if not ok:
        raise AssertionError(message)


@torch.no_grad()
def check_grid():
    # Each channel reads one neighbour. The explicit index oracle catches H/W
    # swaps, flat row wraparound and channel/token interleaving independently.
    head = GlobalLocalHead(2, 3, "guided", 4)
    head.conv.weight.zero_()
    head.conv.bias.zero_()
    head.conv.weight[0, 0, 1, 0] = 1  # west
    head.conv.weight[1, 0, 0, 1] = 1  # north
    x = torch.arange(1, 25, dtype=torch.float32).reshape(1, 12, 2)
    neighbours = torch.zeros_like(x)
    for i in range(12):
        if i % 4:
            neighbours[:, i, 0] = x[:, i - 1, 0]
        if i >= 4:
            neighbours[:, i, 1] = x[:, i - 4, 1]
    residual = []
    hook = head.norm.register_forward_pre_hook(lambda _, args: residual.append(args[0]))
    head(torch.zeros(1, 2), x, (3, 4))
    hook.remove()
    torch.testing.assert_close(residual[0], x + F.gelu(neighbours))


@torch.no_grad()
def check_mask_area():
    image = torch.ones(1, 3, 224, 224)
    k = round(0.1 * 256)
    rng = torch.Generator().manual_seed(0)
    masks = [torch.arange(k)] + [torch.randperm(256, generator=rng)[:k] for _ in range(10)]
    for indices in masks:
        expected = image.clone()
        for i in indices.tolist():
            row, col = divmod(i, 16)
            expected[:, :, 14*row:14*(row + 1), 14*col:14*(col + 1)] = 0
        masked = mask_patches(image, indices, 14)
        torch.testing.assert_close(masked, expected)
        check(masked[0, 0].eq(0).sum() == 26 * 14 * 14, "Wrong occlusion area")
    return {"patches": k, "pixels": k * 14 * 14, "random_repeats": 10}


def check_features(head, features, taxonomy):
    cls, patch, grid = features["cls"], features["patch"], features["grid"]
    with torch.no_grad():
        result = head(cls, patch, grid)
        logits, attn = result["logits"], result["attention"]
        check(logits.shape == (len(cls), 89) and torch.isfinite(logits).all(), "Invalid logits")
        torch.testing.assert_close(result["global"], cls)
        # Aggregation must conserve probability, including non-contiguous healthy IDs.
        merged = coarse_logits(logits, taxonomy.healthy, taxonomy.diseased)
        check(merged.shape == (len(cls), 60), "Expected 60 evaluation classes")
        prob = logits.softmax(1)
        expected = torch.cat([prob[:, taxonomy.healthy].sum(1, keepdim=True),
                              prob[:, taxonomy.diseased]], 1)
        torch.testing.assert_close(merged.softmax(1), expected, rtol=1e-5, atol=1e-7)
        decoded = decode(logits, taxonomy, threshold=0.5)
        torch.testing.assert_close(torch.from_numpy(decoded["flat_prediction"]), expected.argmax(1))
        q = expected[:, 1:].sum(1)
        gated = torch.where(q >= 0.5, expected[:, 1:].argmax(1) + 1, 0)
        torch.testing.assert_close(torch.from_numpy(decoded["prediction"]), gated)
        error = None
        if head.fusion == "global":
            check(attn is None, "CLS-only produced attention")
            torch.testing.assert_close(logits, head.classifier(cls))
        else:
            check(attn.shape == patch.shape[:2] and (attn >= 0).all(), "Invalid weights")
            torch.testing.assert_close(attn.sum(1), torch.ones(len(cls)), atol=1e-6, rtol=0)
            error = (attn.sum(1) - 1).abs().max().item()
            if head.fusion == "mean":
                torch.testing.assert_close(attn, torch.full_like(attn, 1 / patch.size(1)))
                expected = head.classifier(torch.cat([cls, patch.mean(1)], 1))
                torch.testing.assert_close(logits, expected)
            else:
                changed = head(cls.roll(1, 0), patch, grid)["attention"]
                check(not torch.allclose(attn, changed), "Attention ignores CLS")
                shuffled = head(cls, patch, grid, shuffle_attention=True)["attention"]
                torch.testing.assert_close(attn.sort().values, shuffled.sort().values)
                check(not torch.equal(attn, shuffled), "Shuffle did not reorder weights")

    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = head(cls, patch, grid)["logits"]
        loss = F.cross_entropy(mixed, features["targets"])
    check(mixed.dtype == torch.bfloat16 and torch.isfinite(loss), "CPU autocast failed")
    loss.backward()
    check(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()),
          "Invalid head gradients under CPU autocast")
    head.zero_grad(set_to_none=True)
    return {"logits_shape": list(logits.shape), "coarse_logits_shape": list(merged.shape),
            "attention_shape": None if attn is None else list(attn.shape),
            "max_attention_sum_error": error, "cpu_bfloat16_head_forward_backward": True}


def check_model(cfg, features, images, taxonomy):
    torch.manual_seed(0)  # Same randomly initialized ViT-S/14 in every treatment.
    # The training loader ordinarily derives this dimension from the species release.
    cfg["model"]["num_species"] = 1081
    model = PlantHealthModel(cfg, disease_classes=89, initialize=False)
    head = model.disease_head
    shape = check_features(head, features, taxonomy)
    criterion = DiseaseLoss(taxonomy, **cfg["loss"])
    layers = [block.attn.qkv for block in model.backbone.net.blocks]
    check(len(layers) == 12 and all(list(m.enable_lora) == [True, False, True] for m in layers),
          "Expected Q/V adapters in all 12 blocks")
    for name, param in model.named_parameters():
        allowed = name.startswith("disease_head.") or name.endswith((".attn.qkv.lora_A", ".attn.qkv.lora_B"))
        check(allowed == param.requires_grad, f"Unexpected trainable flag for {name}")

    params = parameter_counts(model)
    n_head = parameter_counts(head)["total"]
    n_lora = parameter_counts(model.backbone)["trainable"]
    check(n_lora == 12 * 4 * 384 * cfg["model"]["lora"]["rank"], "Unexpected LoRA count")
    check(params["trainable"] == n_head + n_lora, "Unexpected trainable parameters")
    # B starts at zero, so the first backward pass has no signal for A.
    # One synthetic update makes both factors testable, in both Q and V.
    groups = parameter_groups(model, cfg["train"])
    grouped = [id(p) for group in groups for p in group["params"]]
    check(len(grouped) == len(set(grouped)), "Duplicate optimizer entries")
    check(set(grouped) == {id(p) for p in model.parameters() if p.requires_grad},
          "Optimizer parameter coverage mismatch")
    check({(g["name"], g["lr"]) for g in groups} == {("head", 1e-3), ("backbone", 1e-4)},
          "Full series must share the same head and adapter learning rates")
    optimizer = torch.optim.AdamW(groups)

    def check_input(_, args):
        cls, patch, grid = args[:3]
        check(cls.shape == (len(images), 384) and patch.shape == (len(images), 256, 384)
              and tuple(grid) == (16, 16), "Unexpected ViT-S/14 features")

    hook = head.register_forward_pre_hook(check_input)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)["logits"]
        criterion(logits, features["targets"][:len(images)])[0].backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                check(p.grad is not None and torch.isfinite(p.grad).all(), f"Bad gradient for {name}")
            else:
                check(p.grad is None, f"Gradient reached frozen {name}")
        for layer in layers:
            for factor in (layer.lora_A, layer.lora_B):
                for grad in factor.grad.chunk(2, dim=0):
                    expect_signal = step == 1 or factor is layer.lora_B
                    check(bool(grad.count_nonzero()) == expect_signal, "Unexpected Q/V gradient")
        if step == 0:
            optimizer.step()
    hook.remove()
    for layer in layers:
        q, k, v = layer.merge_AB().detach().chunk(3, dim=0)
        check(q.any() and not k.any() and v.any(), "Adapter touched K or missed Q/V")
    return {**shape, **params, "head": n_head, "qv_lora": n_lora,
            "frozen": params["total"] - params["trainable"], "qv_gradient_blocks": len(layers),
            "k_update_zero": True, "frozen_gradients_absent": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, help="Optional released PlantWild taxonomy JSON")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    if args.taxonomy:
        taxonomy = Taxonomy.load(args.taxonomy)
        labels = {"source": "provided", "sha256": sha256(args.taxonomy.read_bytes()).hexdigest()}
    else:
        taxonomy = Taxonomy([{"id": i, "health": int(i % 3 != 0), "name": str(i)}
                             for i in range(89)])
        labels = {"source": "synthetic non-contiguous healthy IDs"}
    check([c["id"] for c in taxonomy.classes] == list(range(89)), "Expected IDs 0 through 88")
    check(len(taxonomy.healthy) == 30 and len(taxonomy.diseased) == 59, "Expected 30 + 59 labels")
    labels.update(healthy=30, diseased=59)
    features = {"cls": torch.randn(4, 384), "patch": torch.randn(4, 256, 384), "grid": [16, 16],
                "targets": torch.tensor([taxonomy.healthy[0], taxonomy.diseased[0],
                                         taxonomy.healthy[-1], taxonomy.diseased[-1]])}
    check_grid()
    images = torch.randn(2, 3, 224, 224, generator=torch.Generator().manual_seed(0))
    results = {}
    reference = None
    for name, fusion in TREATMENTS.items():
        cfg = read_config(CONFIG, name)
        check(cfg["experiment"] == name and cfg["model"]["fusion"] == fusion, "Wrong fusion")
        settings = {k: v for k, v in cfg.items() if k not in ("experiment", "model")}
        settings["model"] = {k: v for k, v in cfg["model"].items() if k != "fusion"}
        if reference is None:
            reference = settings
        check(settings == reference, "A setting other than fusion differs across treatments")
        results[name] = check_model(cfg, features, images, taxonomy)
    write_json(args.out, {"purpose": "fixture", "production_results": False, "torch": torch.__version__,
                          "source": "synthetic tensors and random ViT-S/14, seed 0",
                          "plant_health": plant_health.__version__, "species_head_classes": 1081,
                          "taxonomy": labels, "mask_area_check": check_mask_area(),
                          "grid_west_north_and_boundaries": True, "only_fusion_varies": True,
                          "input_chw": [3, 224, 224], "cls_dim": 384, "patch_grid": [16, 16],
                          "lr_head": 1e-3, "lr_adapter": 1e-4,
                          "gradient_probe": "CPU FP32, two backward passes with one AdamW step",
                          "treatments": results})


if __name__ == "__main__":
    main()
