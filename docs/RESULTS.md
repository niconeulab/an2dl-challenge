# Reported public leaderboard results

Scores are reported Kaggle public weighted F1, not local validation metrics.

| Experiment | Strategy | Score |
|---|---|---:|
| F01 | DINOv3-S full-data refit, TTA | 0.8289 |
| Nico | ConvNeXt V2 pseudo-label ensemble | 0.8503 |
| Alankar | DINOv2-B ensemble | 0.8534 |
| Annea | DINOv3-B ensemble | 0.8409 |
| T01 | Majority vote | 0.8545 |
| T02 | Five-model hard vote | 0.8533 |
| T03 | Hybrid hard/soft vote | 0.8572 |
| T04 | Hybrid soft vote | 0.8573 |
| T05 | Equal-weight Nico/Alankar soft vote | 0.8613 |
| Geometric | Nico/Alankar geometric mean | 0.8609 |
| T06 | Consensus pseudo-label student, 10% / 20% | 0.8587 / 0.8588 |
| ANNE10 | Nico/Alankar/Annea 45/45/10 | 0.8612 |
| ANNE20 | 40/40/20 | 0.8616 |
| ANNE30 | 35/35/30 | 0.8604 |
| FINAL | 30/50/20 | **0.8641** |
| H01 | Anchor/Swin-B/DINOv2-L 75/12.5/12.5 | 0.8614 |
| H02 | 90/10/0 | 0.8626 |
| H03 | 85/15/0 | 0.8612 |
| H04 | 90/7.5/2.5 | 0.8634 |
| H05 | 85/10/5 | 0.8621 |
| H06 | 80/15/5 | 0.8617 |

## SHA-256 provenance

```text
5c890871c9c0b8384bee426fb5b4a9bb7b196219602e52efce154b7e63e58b28  probs_ensemble_blur_conv_pseudo_BEST.csv
ba26b3f459d588dc7399d7bdffd9ddfc382f011858d8362f27944b0f000d5a1f  probs_ensemble.csv
bbf4cebbf1b3a5402a3bd0fa36cb740bf3d2687350557b8119fb1af4648249a2  probs_anne.csv
009b0f3b21e20b084d47f82baa6177dc24258dfbbb5ed7699269d25d1695dc2e  submission_final_08641.csv
f27e7d9f35c6f7d8137164612ffc07fd3b6f6fd0100082ccb21f42f50a53d750  submission_T05_nico_alankar.csv
```

Both blends were reproduced with the exact submission hashes. The constituent checkpoints in Nico's probability file have not been independently verified. H01–H06 did not improve the final anchor. No private leaderboard performance is claimed. Repeated public leaderboard selection risks overfitting.
