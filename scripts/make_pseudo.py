# Pseudo-labels: turn the most confident test predictions of the teacher ensemble into extra training data.
# Input:  one or more probs_*.csv files (id, p0..p9), e.g. the 5 blur fold files behind LB 0.8425.
# Output: <output_dir>/pseudo.csv (id, label), used by train.py via cfg["train"]["pseudo_csv"].
#
# Balanced: per class we keep the most confident images, in the class proportions of the clean
# training data (folds.csv). The test set has the same proportions as clean train, so this
# matches the real test distribution instead of over-filling the "easy" classes.

import os
import pandas as pd

N_TOTAL = 3000   # total pseudo images (each fold also trains on 2400 real images)
MIN_CONF = 0.50  # never keep an image the ensemble is less sure about than this
# Note: label_smoothing 0.1 caps a single model's confidence at ~0.91, so a threshold
# like 0.95 would keep almost nothing. Ranking per class avoids picking a magic number.


def make_pseudo(cfg, prob_paths, n_total=N_TOTAL, min_conf=MIN_CONF):
    d = cfg["data"]

    # 1. Average the teacher probabilities (all files have the same test ids)
    dfs = [pd.read_csv(p).sort_values("id").reset_index(drop=True) for p in prob_paths]
    prob_cols = [c for c in dfs[0].columns if c != "id"]
    probs = sum(df[prob_cols].values for df in dfs) / len(dfs)

    df = pd.DataFrame({
        "id": dfs[0]["id"],
        "label": probs.argmax(axis=1),
        "conf": probs.max(axis=1),
    })
    df = df[df["conf"] >= min_conf]

    # 2. Class shares of the clean training data (3000 images in folds.csv)
    folds = pd.read_csv(os.path.join(d["root"], d["splits_dir"], "folds.csv"))
    share = folds["label"].value_counts(normalize=True)

    # 3. Per class: the n most confident test images
    parts = []
    for c, s in share.items():
        n_c = int(round(s * n_total))
        parts.append(df[df["label"] == c].nlargest(n_c, "conf"))
    pseudo = pd.concat(parts)

    os.makedirs(cfg["output_dir"], exist_ok=True)
    out_path = os.path.join(cfg["output_dir"], "pseudo.csv")
    pseudo[["id", "label"]].to_csv(out_path, index=False)

    print(f"Teacher = average of {len(prob_paths)} probs files")
    print(f"Kept {len(pseudo)} of {len(dfs[0])} test images (balanced, conf >= {min_conf})")
    print(pseudo.groupby("label")["conf"].agg(n="size", min_conf="min").round(3))
    return out_path