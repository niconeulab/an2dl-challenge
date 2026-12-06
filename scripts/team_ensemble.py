"""Combine three team predictions with strict ID alignment."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROB_COLS = [f"p{i}" for i in range(10)]
NAMES = ("nico", "alankar", "dino")


def load_prediction(path, ids):
    df = pd.read_csv(path, dtype={"id": str})
    if "id" not in df or df["id"].isna().any() or not df["id"].is_unique:
        raise ValueError(f"{path}: missing or duplicated IDs")
    if set(df["id"]) != set(ids):
        raise ValueError(f"{path}: IDs do not match sample_submission.csv")
    df = df.set_index("id").loc[ids]
    if all(c in df.columns for c in PROB_COLS):
        p = df[PROB_COLS].to_numpy(dtype=float)
        if (not np.isfinite(p).all() or (p < 0).any()
                or not np.allclose(p.sum(axis=1), 1, atol=1e-3)):
            raise ValueError(f"{path}: invalid class probabilities")
        p /= p.sum(axis=1, keepdims=True)
        return p.argmax(axis=1), p
    if "label" not in df:
        raise ValueError(f"{path}: expected label or p0..p9")
    y = pd.to_numeric(df["label"], errors="raise").to_numpy()
    if not np.isin(y, np.arange(10)).all():
        raise ValueError(f"{path}: labels must be integers 0..9")
    return y.astype(int), None


def combine(predictions, probabilities, tie_break):
    if all(p is not None for p in probabilities):
        p = sum(w * p for w, p in zip((0.4, 0.4, 0.2), probabilities))
        return p.argmax(axis=1), p, "soft voting (40/40/20)"
    a, b, c = predictions
    preferred = predictions[NAMES.index(tie_break)]
    y = np.where(a == b, a, np.where(a == c, a, np.where(b == c, b, preferred)))
    return y, None, f"majority vote; 3-way ties: {tie_break}"


def main():
    parser = argparse.ArgumentParser()
    for name in NAMES:
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--reference", default="data/sample_submission.csv")
    parser.add_argument("--out", default="outputs/team_ensemble")
    parser.add_argument("--tie-break", choices=NAMES, default="nico")
    args = parser.parse_args()
    ref = pd.read_csv(args.reference, dtype={"id": str})
    ids = ref["id"].tolist()
    if len(ids) != 14736 or ref["id"].isna().any() or not ref["id"].is_unique:
        raise ValueError("Unexpected sample submission")
    loaded = [load_prediction(getattr(args, n), ids) for n in NAMES]
    predictions, probabilities = zip(*loaded)
    y, p, method = combine(predictions, probabilities, args.tie_break)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": ids, "label": y}).to_csv(out / "submission_team.csv", index=False)
    if p is not None:
        probs = pd.DataFrame(p, columns=PROB_COLS)
        probs.insert(0, "id", ids)
        probs.to_csv(out / "probs_team.csv", index=False)
    print(method)
    for i, name in enumerate(NAMES):
        print(f"{name}: agreement with ensemble {(predictions[i] == y).mean():.2%}")
    print("Saved:", (out / "submission_team.csv").resolve())


if __name__ == "__main__":
    main()
