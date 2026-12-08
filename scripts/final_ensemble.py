"""Reproduce the final 30/50/20 soft vote or the historical T05 blend."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

PROB_COLS = [f'p{i}' for i in range(10)]
EXPECTED_IDS = pd.Index([f'test_{i:05d}' for i in range(14736)], name='id')


def load_probs(path, ids=EXPECTED_IDS):
    df = pd.read_csv(path, dtype={'id': str})
    if set(df.columns) != {'id', *PROB_COLS}:
        raise ValueError(f'{path}: expected id and p0..p9')
    if df.id.isna().any() or not df.id.is_unique or set(df.id) != set(ids):
        raise ValueError(f'{path}: invalid or incomplete test IDs')
    p = df.set_index('id').loc[ids, PROB_COLS].to_numpy(dtype=np.float64)
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError(f'{path}: invalid probabilities')
    sums = p.sum(axis=1, keepdims=True)
    if not np.allclose(sums, 1, atol=1e-6, rtol=0):
        raise ValueError(f'{path}: probability rows must sum to one')
    return p / sums


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nico', type=Path, required=True)
    parser.add_argument('--alankar', type=Path, required=True)
    parser.add_argument('--annea', type=Path)
    parser.add_argument('--variant', choices=('final', 'T05'), default='final')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.variant == 'final' and args.annea is None:
        parser.error('--annea is required for the final ensemble')
    nico, alankar = load_probs(args.nico), load_probs(args.alankar)
    if args.variant == 'final':
        probs = 0.30 * nico + 0.50 * alankar + 0.20 * load_probs(args.annea)
        submission_name, probs_name = 'submission_final_08641.csv', 'probs_final.csv'
    else:
        probs = (nico + alankar) / 2
        submission_name, probs_name = 'submission_T05_nico_alankar.csv', 'probs_T05.csv'
    out = args.out or Path('outputs') / args.variant
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'id': EXPECTED_IDS, 'label': probs.argmax(1)}).to_csv(out / submission_name, index=False, lineterminator='\n')
    df = pd.DataFrame(probs, columns=PROB_COLS)
    df.insert(0, 'id', EXPECTED_IDS)
    df.to_csv(out / probs_name, index=False, lineterminator='\n')
    print(f'Saved {len(df)} predictions to {out.resolve()}')


if __name__ == '__main__':
    main()
