# Main results

All scores are percentages.

## Species recognition

The species-adapted DINOv2 achieved **82.05% Top-1**, **96.79% Top-5**, and **43.72% Macro-F1** on the Pl@ntNet-300K test set. Top-1 and Top-5 weight images equally; Macro-F1 weights species equally.

## Disease recognition

The two initialization conditions start from either the original DINOv2 weights or the merged species-adapted weights. Both train a new disease LoRA and classifier on PlantWild. Inference retains the complete disease candidate space.

| Method | Species adaptation | Training | Flat F1 ↑ | Gated F1 ↑ | FPR ↓ | FNR ↓ | Disease accuracy ↑ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | Yes | CNN | 58.70 | 58.38 | 9.11 | 7.87 | 62.13 |
| Direct Mean | No | Basic | 62.36 ± 0.84 | 62.58 | 8.85 | 7.48 | 65.56 |
| Adapted Mean | Yes | Basic | 67.49 ± 0.62 | 67.77 | 7.51 | **5.26** | 70.28 |
| No Species | No | Enhanced | 63.74 ± 0.71 | 63.51 | 8.12 | 7.70 | 66.90 |
| Full | Yes | Enhanced | **68.62 ± 0.39** | **68.37** | **6.34** | 6.56 | **70.52** |

Basic concatenates CLS and mean-pooled patch features, uses cross-entropy in the merged 60-class space and random sampling, and uses a disease LoRA learning rate of 2e-5. Enhanced uses CLS-guided local feature fusion, hierarchical loss, host/status-balanced sampling, and a disease LoRA learning rate of 1e-4. Both use a head learning rate of 1e-3.

ResNet-50 is a separate CNN reference: the repository configuration initializes disease training from its species-pretrained base and uses full fine-tuning. It is therefore marked as species-adapted, but belongs to neither DINOv2 training recipe.

Flat and Gated F1 are 60-class Macro-F1 under flat and health-threshold decoding, respectively. FPR uses all healthy images; FNR uses all diseased images. Disease accuracy also uses **all diseased images**, counting a missed detection as an error. Flat F1 includes the supplied standard deviation where available. Bold marks the best displayed value per metric.

## Effect of species adaptation

Within Basic, adaptation increases Flat Macro-F1 from **62.36% to 67.49%**, a **5.13 percentage-point** gain. Within Enhanced, it increases Flat Macro-F1 from **63.74% to 68.62%**, a **4.88 percentage-point** gain. In both comparisons, species predictions are not used to filter disease candidates; the comparison concerns the transferred model weights.

## Effect of disease-specific training

With species adaptation fixed, Basic → Enhanced increases Flat Macro-F1 by **1.13 percentage points** and Gated Macro-F1 by **0.60 percentage points**. At the respective validation-calibrated thresholds, FPR decreases from **7.51% to 6.34%** (−1.17 points), while FNR increases from **5.26% to 6.56%** (+1.30 points). Disease accuracy increases from **70.28% to 70.52%** (+0.24 points).

This comparison measures the combined training recipe: feature fusion, loss, sampling, and disease LoRA learning rate change together. Separate controls are needed to attribute the difference to any one component.

The manuscript subsection is [main_results.tex](main_results.tex). The same aggregate values are available as [CSV](main_results.csv) and [JSON](main_results.json). Basic Mean here is distinct from the locked Enhanced Mean Local control in Task C.
