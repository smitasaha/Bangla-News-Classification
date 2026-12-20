# src/class_weights.py
"""
Step 5A: balanced class weights, computed from processed TRAIN only.
    w_c = N / (C * n_c)
Saved to results/metrics/class_weights.json (ordered by label ID).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from configs import config as cfg      # noqa: E402
from utils import save_json, load_json  # noqa: E402

WEIGHTS_FILE = cfg.METRICS_DIR / "class_weights.json"


def compute_class_weights():
    df = pd.read_csv(cfg.PROCESSED_FILES["train"], encoding="utf-8-sig", usecols=["label_id"])
    C = len(cfg.LABELS)
    counts = np.bincount(df["label_id"].values, minlength=C).astype(np.float64)
    if (counts == 0).any():
        raise ValueError(f"A class has zero training samples: {counts.tolist()}")
    N = counts.sum()
    weights = N / (C * counts)
    # sanity: weighted class mass is equal across classes, and sums to N
    assert np.allclose(weights * counts, N / C)
    assert np.isclose((weights * counts).sum(), N)
    return counts.astype(int), weights


def save_class_weights():
    counts, weights = compute_class_weights()
    out = {
        "formula": "w_c = N / (C * n_c)",
        "source": "processed train.csv only",
        "n_train": int(counts.sum()),
        "num_classes": len(cfg.LABELS),
        "by_id": {str(i): {"label": cfg.ID2LABEL[i], "count": int(counts[i]),
                           "weight": float(weights[i])} for i in range(len(cfg.LABELS))},
        "weights_in_id_order": [float(w) for w in weights],
    }
    cfg.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    save_json(out, WEIGHTS_FILE)
    return out


def load_class_weights_tensor():
    """Return a float32 torch tensor of weights ordered by label ID (loads or creates the file)."""
    import torch
    if not WEIGHTS_FILE.exists():
        save_class_weights()
    w = load_json(WEIGHTS_FILE)["weights_in_id_order"]
    return torch.tensor(w, dtype=torch.float32)


if __name__ == "__main__":
    out = save_class_weights()
    print(f"N_train={out['n_train']:,}  C={out['num_classes']}  formula: {out['formula']}\n")
    print(f"{'id':>2}  {'count':>6}  {'weight':>7}  label")
    for i, r in out["by_id"].items():
        print(f"{i:>2}  {r['count']:>6,}  {r['weight']:>7.4f}  {r['label']}")
    print(f"\nSaved: {WEIGHTS_FILE}")