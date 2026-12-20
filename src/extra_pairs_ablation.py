# src/extra_pairs_ablation.py
"""
Exploratory ablation: probability averages BanglaBERT+mBERT and XLM-R+mBERT.
Uses saved predictions only (no retraining, no GPU). Run AFTER reevaluate_new_test.py.
  python src\\extra_pairs_ablation.py
Writes newtest_extra_pairs_*.csv in results\\metrics. Existing results are not modified.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from configs import config as cfg          # noqa: E402

C = len(cfg.LABELS)
IDS = list(range(C))
PRED, OUT = cfg.PREDICTIONS_DIR, cfg.METRICS_DIR
SEED, N_BOOT = cfg.SEED, 2000
PROB = [f"prob_{i}" for i in IDS]


def confusion(y, p):
    return np.bincount(y * C + p, minlength=C * C).reshape(C, C)


def per_class_f1(y, p):
    cm = confusion(y, p); tp = np.diag(cm)
    d = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)


def mf1(y, p):
    return float(per_class_f1(y, p).mean())


def summarize(y, p):
    cm = confusion(y, p); tp = np.diag(cm).astype(float); sup = cm.sum(1)
    prec = np.where(cm.sum(0) > 0, tp / np.maximum(cm.sum(0), 1), 0.0)
    rec = np.where(sup > 0, tp / np.maximum(sup, 1), 0.0)
    return {"accuracy": float((p == y).mean()), "macro_precision": float(prec.mean()),
            "macro_recall": float(rec.mean()), "macro_f1": mf1(y, p),
            "weighted_f1": float((per_class_f1(y, p) * sup).sum() / sup.sum())}


def load_probs(split, rid):
    """Saved softmax probabilities per system, rows ordered by `rid` (row_id)."""
    files = {"banglabert": f"banglabert_{split}_predictions.csv",
             "mbert": f"mbert_{split}_predictions.csv",
             "xlm_roberta": f"xlm_roberta_{split}_predictions.csv"}
    P, y = {}, None
    for k, f in files.items():
        d = pd.read_csv(PRED / f).set_index("row_id")
        P[k] = d.loc[rid, PROB].values
        yy = d.loc[rid, "true_id"].values.astype(np.int64)
        assert y is None or (y == yy).all(), "labels disagree between models"
        y = yy
    P["A_avg_banglabert+xlm_roberta"] = (P["banglabert"] + P["xlm_roberta"]) / 2
    P["X1_avg_banglabert+mbert"] = (P["banglabert"] + P["mbert"]) / 2
    P["X2_avg_xlm_roberta+mbert"] = (P["xlm_roberta"] + P["mbert"]) / 2
    return P, y


ORDER = ["banglabert", "xlm_roberta", "mbert", "A_avg_banglabert+xlm_roberta",
         "X1_avg_banglabert+mbert", "X2_avg_xlm_roberta+mbert"]

# ---------------- clean test ----------------
ids = pd.read_csv(OUT / "newtest_row_ids.csv")
rid = ids["row_id"].values
Pt, yt = load_probs("test", rid)
assert (yt == ids["true_id"].values).all(), "clean-test labels disagree with newtest_row_ids.csv"
preds = {k: Pt[k].argmax(1) for k in ORDER}

b_file = PRED / "stage2_B_feature_LR_mean_test_predictions.csv"
b = pd.read_csv(b_file).set_index("row_id").loc[rid]
assert (b["true_id"].values == yt).all()
preds["B_feature_LR_mean (reference)"] = b["pred_id"].values.astype(np.int64)

rows = []
for k, p in preds.items():
    rows.append({"system": k, "type": ("pre-planned" if k.startswith(("A_", "B_", "banglabert", "xlm", "mbert"))
                                       else "EXPLORATORY"), **summarize(yt, p)})
res = pd.DataFrame(rows).round(4)

rng = np.random.RandomState(SEED)
boots = [rng.randint(0, len(yt), len(yt)) for _ in range(N_BOOT)]
comps = [("X1_avg_banglabert+mbert", "banglabert"), ("X2_avg_xlm_roberta+mbert", "banglabert"),
         ("X1_avg_banglabert+mbert", "A_avg_banglabert+xlm_roberta"),
         ("X2_avg_xlm_roberta+mbert", "A_avg_banglabert+xlm_roberta"),
         ("X1_avg_banglabert+mbert", "B_feature_LR_mean (reference)"),
         ("X2_avg_xlm_roberta+mbert", "B_feature_LR_mean (reference)")]
crow = []
for x, base in comps:
    d = np.array([mf1(yt[i], preds[x][i]) - mf1(yt[i], preds[base][i]) for i in boots])
    crow.append({"comparison": f"{x} vs {base}", "gain": mf1(yt, preds[x]) - mf1(yt, preds[base]),
                 "ci95_low": np.percentile(d, 2.5), "ci95_high": np.percentile(d, 97.5)})
cmp_df = pd.DataFrame(crow).round(4)
pcf = pd.DataFrame({k: per_class_f1(yt, preds[k]) for k in preds}, index=cfg.LABELS).round(3)

# ---------------- validation (averaging has no fitted parameters) ----------------
vrid = pd.read_csv(PRED / "banglabert_validation_predictions.csv")["row_id"].values
Pv, yv = load_probs("validation", vrid)
vrows = [{"system": k, **summarize(yv, Pv[k].argmax(1))} for k in ORDER]
vres = pd.DataFrame(vrows).round(4)

res.to_csv(OUT / "newtest_extra_pairs_results.csv", index=False)
cmp_df.to_csv(OUT / "newtest_extra_pairs_comparisons.csv", index=False)
pcf.to_csv(OUT / "newtest_extra_pairs_per_class_f1.csv", encoding="utf-8-sig")
vres.to_csv(OUT / "validation_extra_pairs_results.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", None)
print("=" * 100 + f"\nCLEAN TEST (n={len(yt):,}). EXPLORATORY rows are the two new pairs\n" + "=" * 100)
print(res.to_string(index=False))
print("\nPaired bootstrap (2,000 resamples), exploratory:")
print(cmp_df.to_string(index=False))
print("\nPer-class F1 (clean test):")
print(pcf.to_string())
print("\n" + "=" * 100 + f"\nVALIDATION (n={len(yv):,}, no fitted parameters)\n" + "=" * 100)
print(vres.to_string(index=False))
print(f"\nSaved to {OUT}")