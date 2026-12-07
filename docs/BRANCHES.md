# Branch inventory and delivery checklist

Audit date: 2026-12-07. Branches listed below were inspected against `main`. Keep original branches until the team confirms the final report is complete. No branch deletion or history rewriting is required.

## Delivery / primary source branches

| Branch | Role | Action |
|---|---|---|
| `marti/final-delivery` (proposed) | Final submission script, README, results and provenance; based on `nico/pseudo-blur` | Review with team before merge |
| `nico/pseudo-blur` | ConvNeXtV2 clean K-fold, blur, EMA and optional pseudo-label training | Preserve; export exact winning run config and notebook |
| `alg/first` | Alien detection, near-duplicate inspection; checked-in model is ConvNeXtV2 | Preserve; Alankar to add winning DINOv2 notebook/config and training provenance |
| `annea/my-work` | DINOv3 ViT-Base, TTA and class-logit adjustments | Preserve for report and reproducibility |
| `marti/team-ensemble` | Earlier 3-model voting and DINOv3 experiment history | Preserve; final T05 is a different algorithm |
| `marti/full-clean-kaggle` | DINOv3 all-3000-clean training and inference | Preserve for report |
| `main` | Existing shared baseline | No changes until review |

## Experimental history

| Branch | Role |
|---|---|
| `marti/dinov3-new-improvements` | DINOv3 training, metrics and experimental improvements |
| `marti/testing-branch` | Earlier DINOv3 integration |
| `nico/blur` | Blur augmentation and K-fold |
| `nico/dino-blur` | DINOv3 ViT-Base with blur |
| `nico/kfold` | Earlier K-fold |
| `nico/kfold-clean` | 3,000-image clean K-fold |
| `nico/color-norm` | Gray World preprocessing |
| `nico/pseudo-balanced` | Balanced pseudo labels |
| `nico/pseudolabel` | Earlier pseudo-label experiment |

## Already incorporated in current main

These three branches had no commits ahead of main at audit time. They are candidates for archival **after team approval**; do not delete them today.

- `nico/alien-filter`
- `nico/color-aug`
- `nico/testing-branch`

## Before final submission

- [ ] Nico: save exact winning Kaggle notebook, checkpoint identifiers, actual hyperparameters and probability export details.
- [ ] Alankar: save exact winning DINOv2 code/config, notebook and probability export details.
- [ ] Verify input CSV SHA-256 hashes against `RESULTS.md`.
- [ ] Regenerate T05 using the README command.
- [ ] Report local validation separately from public leaderboard scores.
- [ ] Document permitted data usage, including pseudo-labeling if used.
- [ ] Review shared branch changes with the team, then choose whether to merge to main.
- [ ] Leave all historical branches accessible until the report is finalized.
