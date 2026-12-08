# Branch inventory

| Branch | Role |
|---|---|
| `marti/final-delivery` | Final 30/50/20 ensemble and documentation |
| `marti/team-ensemble` | Historical team voting experiments |
| `marti/full-clean-kaggle` | DINOv3-S full-data refit (F01) |
| `marti/dinov3-new-improvements` | DINOv3-S training and validation experiments |
| `marti/testing-branch` | Duplicate development ref |
| `nico/pseudo-blur` | ConvNeXt V2 clean K-fold and pseudo-label training |
| `alg/first` | Cleaning and earlier experiments |
| `annea/my-work` | Earlier DINOv3-B work |

Alankar's final DINOv2 implementation is available in [alg/dinov2_kfold](https://github.com/alankargupta/an2dl-challenge/tree/alg/dinov2_kfold) in his fork.

The final blend uses Annea's DINOv3-B, not Martina's DINOv3-S. The delivery notebooks are separate from this branch. DINOv3-S experiments use different validation splits as cleaning progresses. The EMA backup is retained as historical experimental code. Preserve Git history and review any merge to main with the team.
