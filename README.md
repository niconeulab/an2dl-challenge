# AN2DL — galaxy image classification

Best reported public weighted F1: **0.8641**, using ConvNeXt V2 (30%), DINOv2-B (50%) and DINOv3-B (20%). This is not a local validation score.

## Reproduce the final submission

Install `numpy` and `pandas`. Obtain the three original probability CSVs from the team or the ensemble notebook's external artifacts. Place them in `outputs/inputs/`.

```bash
python scripts/final_ensemble.py --nico outputs/inputs/probs_ensemble_blur_conv_pseudo_BEST.csv --alankar outputs/inputs/probs_ensemble.csv --annea outputs/inputs/probs_anne.csv --out outputs/final
```

The script validates and aligns all 14,736 test IDs, averages class probabilities and exports `submission_final_08641.csv` and `probs_final.csv`. To reproduce the earlier 0.8613 ensemble, use `--variant T05` and omit `--annea`.

## Experimental history

- [Results and hashes](docs/RESULTS.md)
- [Branch inventory](docs/BRANCHES.md)
- [DINOv3-S training and full-data refit](https://github.com/niconeulab/an2dl-challenge/tree/marti/full-clean-kaggle)
- [DINOv2-B training](https://github.com/alankargupta/an2dl-challenge/tree/alg/dinov2_kfold)
- [ConvNeXt V2 training](https://github.com/niconeulab/an2dl-challenge/tree/nico/pseudo-blur)

The training code inherited on this branch uses a tracked debug configuration, not the exact winning ConvNeXt configuration. Running `main.py` does not reproduce the final ensemble. The separately delivered notebooks document training and inference. Probability files, datasets and checkpoints are external inputs. Exact end-to-end retraining of every historical run has not been verified.
