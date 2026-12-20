# src/analyze_conflicts.py
"""Characterize duplicate / conflicting-label texts using TRAIN and VALIDATION only."""
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as cfg          # noqa: E402
from inspect_data import read_csv_robust, text_key  # noqa: E402

T, L = cfg.TEXT_COLUMN, cfg.LABEL_COLUMN


def load(name):
    df, _ = read_csv_robust(Path(cfg.SPLIT_FILES[name]))
    df = df[[T, L]].dropna().copy()
    df[L] = df[L].str.strip()
    df["_key"] = df[T].map(text_key)
    return df


def analyse(name, df):
    g = df.groupby("_key")[L].agg(lambda x: sorted(set(x)))
    rows_per_key = df.groupby("_key").size()
    print(f"\n===== {name.upper()} =====")
    print(f"rows={len(df):,}  unique texts={len(g):,}")
    print("distinct labels per text:", dict(sorted(Counter(g.map(len)).items())))
    print("rows per text (1,2,3,...):", dict(sorted(Counter(rows_per_key).items())))

    pairs = Counter()
    for labels in g:
        if len(labels) > 1:
            pairs.update(combinations(labels, 2))
    print("\nTop co-occurring label pairs (within the same text):")
    for (a, b), n in pairs.most_common(12):
        print(f"  {n:>5}  {a}  <->  {b}")
    return g


def policy_preview(df):
    n0 = len(df)
    b = df.drop_duplicates(["_key", L])
    nlab = df.groupby("_key")[L].transform("nunique")
    c = b[b["_key"].isin(df.loc[nlab == 1, "_key"])].drop_duplicates("_key")
    # c: keep only texts with a single label, one row each (strictest)
    print("\nTRAIN size under policies:")
    print(f"  as-is                                   : {n0:,}")
    print(f"  drop exact (text,label) duplicates      : {len(b):,}")
    print(f"  drop ALL conflicting-label texts too    : {len(c):,}")
    print("\n  class counts, 'drop exact duplicates':")
    print(b[L].value_counts().to_string())


if __name__ == "__main__":
    tr, va = load("train"), load("validation")
    analyse("train", tr)
    analyse("validation", va)
    policy_preview(tr)

    k_tr = set(tr["_key"])
    in_tr = va["_key"].isin(k_tr)
    print(f"\nValidation rows whose text is also in TRAIN: {int(in_tr.sum()):,} "
          f"({100*in_tr.mean():.1f}%)")