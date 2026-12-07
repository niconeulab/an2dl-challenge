# AN2DL — galaxy image classification

Delivery candidate, based on `nico/pseudo-blur`. The best reported public leaderboard score is **0.8613**, obtained by equal-weight soft voting of two independently developed model ensembles (Nico and Alankar). This is not a local validation result.

## Reproduce the final submission (T05)

Install NumPy and pandas if needed:

```bash
python -m pip install numpy pandas
```

Obtain the two original probability CSV files from the team (not the hard-label submissions):

- Nico: `probs_ensemble_blur_conv_pseudo_BEST.csv`
- Alankar: `probs_ensemble.csv`

Store them locally, for example in `outputs/inputs/`. Neither probabilities nor checkpoints are included in this package.

```bash
python scripts/final_ensemble.py --nico outputs/inputs/probs_ensemble_blur_conv_pseudo_BEST.csv --alankar outputs/inputs/probs_ensemble.csv --out outputs/T05
```

Outputs:

- `outputs/T05/submission_T05_nico_alankar.csv`: 14,736 labels.
- `outputs/T05/probs_T05.csv`: class probabilities for possible analyses.

The script checks unique and complete IDs, aligns by ID, validates probabilities and averages the two probability matrices before taking argmax. DINOv3 is deliberately excluded from this final blend.

## Training and experimental history

- [Branch inventory](docs/BRANCHES.md): code locations, retained experiments and open integration tasks.
- [Reported results](docs/RESULTS.md): experiment history, input hashes and limitations.

The ConvNeXtV2 training code inherited from `nico/pseudo-blur` includes the cleaned splits, augmentation, K-fold, EMA, warmup, gradient clipping and optional pseudo labels. Its tracked config is a debug config, **not the exact winning Kaggle run configuration**. Do not treat running `main.py` as reproducing the final ensemble. Alankar's winning DINOv2 training configuration and notebook still need to be added by its author. The final prediction can be regenerated exactly from the two saved inputs; complete end-to-end training reproducibility is pending.
