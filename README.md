# AN2DL — Historical team ensemble experiments

Historical experimental branch. Keep original configurations and splits.

Holdout training: `python main.py --config config/dinov3.yaml`.

Full-data refit: `python -m scripts.full_pipeline --data-root data`.

The EMA backup is retained as experimental source, not an active entry point.

See [final-delivery](https://github.com/niconeulab/an2dl-challenge/tree/marti/final-delivery) for the final ensemble and reproduction instructions.
