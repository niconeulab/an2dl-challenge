"""Reproduce T05 (equal-weight soft voting of Nico and Alankar)."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROB_COLS = [f"p{i}" for i in range(10)]
EXPECTED_IDS = pd.Index([f"test_{i:05d}" for i in range(14736)], name="id")


def load_probs(path, ids=EXPECTED_IDS):
    df = pd.read_csv(path, dtype={"id": str})
    if set(df.columns) != {"id", *PROB_COLS}:
        raise ValueError(f"{path}: expected id and p0..p9")
    if df["id"].isna().any() or not df["id"].is_unique:
        raise ValueError(f"{path}: missing or duplicate IDs")
    if set(df["id"]) != set(ids):
        raise ValueError(f"{path}: unexpected or missing test IDs")
    p = df.set_index("id").loc[ids, PROB_COLS].to_numpy(dtype=np.float64)
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError(f"{path}: invalid probabilities")
    sums = p.sum(axis=1, keepdims=True)
    if not np.allclose(sums, 1, atol=1e-6, rtol=0):
        raise ValueError(f"{path}: probability rows must sum to one")
    return p / sums


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nico", type=Path, required=True)
    parser.add_argument("--alankar", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/T05"))
    args = parser.parse_args()
    nico = load_probs(args.nico)
    alankar = load_probs(args.alankar)
    probs = (nico + alankar) / 2
    labels = probs.argmax(axis=1)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": EXPECTED_IDS, "label": labels}).to_csv(
        args.out / "submission_T05_nico_alankar.csv", index=False
    )
    df = pd.DataFrame(probs, columns=PROB_COLS)
    df.insert(0, "id", EXPECTED_IDS)
    df.to_csv(args.out / "probs_T05.csv", index=False)
    print(f"Predictions: {len(labels)}")
    print(f"Model agreement: {(nico.argmax(1) == alankar.argmax(1)).mean():.2%}")
    print(f"Outputs: {args.out.resolve()}")


if __name__ == "__main__":
    main()
