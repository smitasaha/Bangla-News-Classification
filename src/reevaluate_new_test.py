# src/reevaluate_new_test.py
"""
Re-evaluate all five systems on the CLEANED test set using saved predictions (no retraining, no GPU).
  python src\\reevaluate_new_test.py --path "D:\\Bangla_News_Classification\\data\\processed\\test.csv"
The OLD test set is read from the raw data\\labeled\\test.csv (row order = row_id of the saved predictions).
Stops if the new test is not a subset of the old test, or if any label disagrees.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from configs import config as cfg                                      # noqa: E402
from utils import read_csv_robust, text_key, save_json                 # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--path", required=True)
ap.add_argument("--text-col", default="text")
ap.add_argument("--label-col", default="label")
a = ap.parse_args()

C = len(cfg.LABELS)
IDS = list(range(C))
OUT, PRED = cfg.METRICS_DIR, cfg.PREDICTIONS_DIR
SEED, N_BOOT = cfg.SEED, 2000

SYSTEMS = {
    "banglabert": PRED / "banglabert_test_predictions.csv",
    "mbert": PRED / "mbert_test_predictions.csv",
    "xlm_roberta": PRED / "xlm_roberta_test_predictions.csv",
    "A_avg_banglabert+xlm_roberta": PRED / "stage2_A_avg_banglabert+xlm_roberta_test_predictions.csv",
    "B_feature_LR_mean": PRED / "stage2_B_feature_LR_mean_test_predictions.csv",
}
OLD_MACRO_F1 = {"banglabert": 0.8940, "mbert": 0.8608, "xlm_roberta": 0.8813,
                "A_avg_banglabert+xlm_roberta": 0.8984, "B_feature_LR_mean": 0.9008}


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
    return {"n": int(len(y)), "accuracy": float((p == y).mean()),
            "macro_precision": float(prec.mean()), "macro_recall": float(rec.mean()),
            "macro_f1": mf1(y, p), "weighted_f1": float((per_class_f1(y, p) * sup).sum() / sup.sum())}


# ---------------- NEW (clean) test ----------------
new, enc = read_csv_robust(Path(a.path), cfg.CSV_ENCODING_CANDIDATES)
print(f"new test file columns: {list(new.columns)}")
assert a.text_col in new.columns and a.label_col in new.columns, "check --text-col / --label-col"
new["_key"] = new[a.text_col].fillna("").map(text_key)
new["_lab"] = new[a.label_col].astype(str).str.strip()
unknown = sorted(set(new["_lab"]) - set(cfg.LABEL2ID))
assert not unknown, f"labels not in config: {unknown}"
print(f"new test rows: {len(new):,} | unique texts: {new['_key'].nunique():,}")
assert not new["_key"].duplicated().any(), "new test still has duplicate texts"

# ---------------- OLD test: raw file; row_id = row index (as in prepare_splits.py) ----------------
old, _ = read_csv_robust(Path(cfg.SPLIT_FILES["test"]), cfg.CSV_ENCODING_CANDIDATES)
assert len(old) == 19137, f"raw old test has {len(old)} rows, expected 19,137"
old["row_id"] = old.index.astype(int)
old["_key"] = old[cfg.TEXT_COLUMN].fillna("").map(text_key)
old["label_id"] = old[cfg.LABEL_COLUMN].astype(str).str.strip().map(cfg.LABEL2ID)
first = old.drop_duplicates("_key", keep="first").set_index("_key")

missing = ~new["_key"].isin(first.index)
if missing.any():
    sys.exit(f"[STOP] {int(missing.sum())} new-test rows are NOT in the old test set, so no saved predictions "
             f"exist for them. Tell me and I'll give you the GPU path.")
rid = first.loc[new["_key"], "row_id"].values
old_lab = first.loc[new["_key"], "label_id"].values
y = new["_lab"].map(cfg.LABEL2ID).values.astype(np.int64)
bad = int((old_lab != y).sum())
if bad:
    sys.exit(f"[STOP] {bad} rows have a different label than in the old test file. Check the new file.")
print("matched every new-test row to the old test set; labels agree on every row")

for sp in ("train", "validation"):
    k = set(pd.read_csv(cfg.PROCESSED_FILES[sp], encoding="utf-8-sig", usecols=[cfg.TEXT_COLUMN],
                        dtype=str)[cfg.TEXT_COLUMN].fillna("").map(text_key))
    print(f"new-test rows whose text is in {sp}: {int(new['_key'].isin(k).sum())}")

# ---------------- saved predictions for the matched rows ----------------
probs, preds = {}, {}
for name, f in SYSTEMS.items():
    d = pd.read_csv(f).set_index("row_id")
    assert len(d) == 19137, f"{name}: prediction file has {len(d)} rows"
    assert (d.loc[rid, "true_id"].values == y).all(), f"{name}: saved labels disagree with the new test labels"
    probs[name] = d.loc[rid, [f"prob_{i}" for i in IDS]].values
    preds[name] = probs[name].argmax(1)
    assert (preds[name] == d.loc[rid, "pred_id"].values).all(), f"{name}: argmax != saved pred_id"

# ---------------- metrics ----------------
rows, full = [], {}
for name in SYSTEMS:
    s = summarize(y, preds[name])
    rows.append({"system": name, **s, "old_test_macro_f1": OLD_MACRO_F1[name],
                 "change_vs_old": s["macro_f1"] - OLD_MACRO_F1[name]})
    full[name] = {"overall": s, "per_class": classification_report(
        y, preds[name], labels=IDS, target_names=cfg.LABELS, output_dict=True, zero_division=0)}
    pd.DataFrame(confusion(y, preds[name]), index=cfg.LABELS, columns=cfg.LABELS).to_csv(
        OUT / f"newtest_{name}_confusion_matrix.csv", encoding="utf-8-sig")
res = pd.DataFrame(rows).round(4)

rng = np.random.RandomState(SEED)
boots = [rng.randint(0, len(y), len(y)) for _ in range(N_BOOT)]
comps = [("A_avg_banglabert+xlm_roberta", "banglabert", "pre-planned"),
         ("B_feature_LR_mean", "banglabert", "pre-planned"),
         ("B_feature_LR_mean", "A_avg_banglabert+xlm_roberta", "additional (exploratory)")]
crow = []
for x, base, tag in comps:
    d = np.array([mf1(y[b], preds[x][b]) - mf1(y[b], preds[base][b]) for b in boots])
    crow.append({"comparison": f"{x} vs {base}", "type": tag,
                 "gain": mf1(y, preds[x]) - mf1(y, preds[base]),
                 "ci95_low": np.percentile(d, 2.5), "ci95_high": np.percentile(d, 97.5)})
cmp_df = pd.DataFrame(crow).round(4)
pcf = pd.DataFrame({n: per_class_f1(y, preds[n]) for n in SYSTEMS}, index=cfg.LABELS).round(3)

res.to_csv(OUT / "newtest_results.csv", index=False)
cmp_df.to_csv(OUT / "newtest_paired_comparisons.csv", index=False)
pcf.to_csv(OUT / "newtest_per_class_f1.csv", encoding="utf-8-sig")
save_json({"n_rows": int(len(y)), "source_file": a.path, "metrics": full,
           "comparisons": cmp_df.to_dict("records")}, OUT / "newtest_metrics.json")
pd.DataFrame({"row_id": rid, "true_id": y}).to_csv(OUT / "newtest_row_ids.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", None)
print("\n" + "=" * 110 + f"\nCLEAN TEST SET RESULTS (n={len(y):,}); old_test_macro_f1 is from the earlier report\n" + "=" * 110)
print(res.to_string(index=False))
print("\nPaired bootstrap (2,000 resamples):")
print(cmp_df.to_string(index=False))
print("\nPer-class F1:")
print(pcf.to_string())
print(f"\nSaved newtest_* files to {OUT}. Old results were not modified.")