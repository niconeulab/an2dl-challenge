# Reported public leaderboard results

Scores are the team's reported Kaggle public leaderboard values, not independently measured validation scores.

| Experiment | Strategy | Score |
|---|---|---:|
| F01 | DINOv3 training on all 3,000 cleaned images, TTA | 0.8289 |
| Nico best | ConvNeXtV2 ensemble, K-fold/blur/pseudo-label approach | 0.8503 |
| Alankar best | DINOv2-based ensemble, exact training details pending | 0.8534 |
| T01 | Majority vote of Nico, Alankar, DINOv3; ties Nico | 0.8545 |
| T02 | Five-model hard-vote variant | 0.8533 |
| T03 | 50% Nico soft + 30% Alankar hard + 20% DINOv3 hard; ties T01 | 0.8572 |
| T04 | 45% Nico soft + 45% Alankar soft + 10% DINOv3 hard; ties T03 | 0.8573 |
| T05 | Equal-weight soft vote of Nico and Alankar | **0.8613** |

## T05 provenance

- Test images: 14,736; 10 classes.
- Nico and Alankar agree on 13,491 images (91.55%).
- T05 differs from T04 on 325 images (2.21%).
- T05 excludes DINOv3: adding weaker, differently calibrated hard predictions did not improve this particular blend on the public leaderboard.
- T05 reproduction was tested against the original submission with exact byte-for-byte equality.

SHA-256 (original artifacts):

```text
5c890871c9c0b8384bee426fb5b4a9bb7b196219602e52efce154b7e63e58b28  probs_ensemble_blur_conv_pseudo_BEST.csv
ba26b3f459d588dc7399d7bdffd9ddfc382f011858d8362f27944b0f000d5a1f  probs_ensemble.csv
f27e7d9f35c6f7d8137164612ffc07fd3b6f6fd0100082ccb21f42f50a53d750  submission_T05_nico_alankar.csv
```

No claim about private leaderboard performance is made. Model diversity and calibration should be evaluated using aligned out-of-fold probabilities rather than repeated public leaderboard selection.
