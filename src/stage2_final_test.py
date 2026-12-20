# src/stage2_final_test.py
"""
Stage 2 final evaluation (pre-registered, runs ONCE on the test set).
  python src\\stage2_final_test.py
Method A: average softmax of banglabert + xlm_roberta.
Method B: StandardScaler + LogisticRegression(C=0.001, balanced) on concatenated mean-pooled
          features of all three models, fitted on ALL validation rows.
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from configs import config as cfg          # noqa: E402
from utils import save_json                # noqa: E402

MODELS = list(cfg.MODELS)
FEAT = cfg.RESULTS_DIR / "features"
OUT = cfg.METRICS_DIR
C_NUM = len(cfg.LABELS)
IDS = list(range(C_NUM))
SEED = cfg.SEED
N_BOOT = 2000
LOCK = OUT / "stage2_test_LOCK.json"

PREREG = {
    "method_A": "avg softmax of banglabert + xlm_roberta (equal weights)",
    "method_B": "mean-pooled features x3 models, per-column StandardScaler, "
                "LogisticRegression(L2, C=0.001, class_weight=balanced, max_iter=200), fit on all validation rows",
    "references": MODELS, "primary_metric": "test macro-F1",
    "comparisons": ["A vs banglabert", "B vs banglabert"],
    "bootstrap": f"paired, {N_BOOT} resamples of test rows, seed {SEED}",
}


def confusion(y, p):
    return np.bincount(y * C_NUM + p, minlength=C_NUM ** 2).reshape(C_NUM, C_NUM)


def per_class_f1(y, p):
    cm = confusion(y, p)
    tp = np.diag(cm); d = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)


def mf1(y, p):
    return float(per_class_f1(y, p).mean())


def summarize(y, p):
    cm = confusion(y, p)
    tp = np.diag(cm).astype(float)
    prec = np.where(cm.sum(0) > 0, tp / np.maximum(cm.sum(0), 1), 0.0)
    rec = np.where(cm.sum(1) > 0, tp / np.maximum(cm.sum(1), 1), 0.0)
    sup = cm.sum(1)
    return {"n": int(len(y)), "accuracy": float((p == y).mean()),
            "macro_precision": float(prec.mean()), "macro_recall": float(rec.mean()),
            "macro_f1": mf1(y, p), "weighted_f1": float((per_class_f1(y, p) * sup).sum() / sup.sum())}


def load(split):
    D = {k: {n: np.load(FEAT / f"{k}_{split}_{n}.npy") for n in ("mean", "logits", "row_ids", "labels")}
         for k in MODELS}
    ref = D[MODELS[0]]
    for k in MODELS:
        for n in ("mean", "logits"):
            assert np.isfinite(D[k][n]).all(), f"non-finite values in {k}/{split}/{n}"
        assert (D[k]["row_ids"] == ref["row_ids"]).all(), f"row_id mismatch {k}/{split}"
        assert (D[k]["labels"] == ref["labels"]).all(), f"label mismatch {k}/{split}"
    return D, ref["row_ids"], ref["labels"].astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-rerun", action="store_true",
                    help="only for technical failures; document it in your methods")
    args = ap.parse_args()
    if LOCK.exists() and not args.allow_rerun:
        sys.exit(f"[STOP] Test evaluation already ran ({LOCK}). Re-running would break the pre-registration.")

    Dv, _, yv = load("validation")
    Dt, row_ids, yt = load("test")
    flag = pd.read_csv(cfg.PROCESSED_FILES["test"], encoding="utf-8-sig", usecols=["row_id", "text_in_train"])
    assert (flag["row_id"].values == row_ids).all(), "test feature order != processed test CSV"
    in_train = flag["text_in_train"].values.astype(bool)
    print(f"validation rows (fit): {len(yv):,} | test rows: {len(yt):,} | test rows with text in train: {in_train.sum():,}")

    save_json({"prereg": PREREG, "started": datetime.now().isoformat(timespec="seconds")}, LOCK)

    # ---- fit Method B on ALL validation rows ----
    Xv = np.concatenate([Dv[k]["mean"] for k in MODELS], 1)
    Xt = np.concatenate([Dt[k]["mean"] for k in MODELS], 1)
    sc = StandardScaler().fit(Xv)
    clf = LogisticRegression(C=0.001, max_iter=200, class_weight="balanced").fit(sc.transform(Xv), yv)
    assert list(clf.classes_) == IDS
    print(f"method B fitted | solver iterations: {int(np.max(clf.n_iter_))} (cap 200)")
    joblib.dump({"scaler": sc, "clf": clf, "models": MODELS, "feature": "mean-pooled last hidden state"},
                cfg.MODELS_DIR / "stage2_methodB_lr.joblib")

    # ---- probabilities on test ----
    probs = {f"single_{k}": softmax(Dt[k]["logits"], axis=1) for k in MODELS}
    probs["A_avg_banglabert+xlm_roberta"] = (probs["single_banglabert"] + probs["single_xlm_roberta"]) / 2
    probs["B_feature_LR_mean"] = clf.predict_proba(sc.transform(Xt))

    # ---- metrics ----
    rng = np.random.RandomState(SEED)
    boots = [rng.randint(0, len(yt), len(yt)) for _ in range(N_BOOT)]
    base = probs["single_banglabert"].argmax(1)
    rows, full = [], {}
    for name, P in probs.items():
        p = P.argmax(1)
        s = summarize(yt, p)
        r = {"method": name, **s,
             "macro_f1_no_text_overlap": mf1(yt[~in_train], p[~in_train]),
             "macro_f1_text_overlap": mf1(yt[in_train], p[in_train]),
             "gain_vs_banglabert": mf1(yt, p) - mf1(yt, base)}
        if name != "single_banglabert":
            d = np.array([mf1(yt[b], p[b]) - mf1(yt[b], base[b]) for b in boots])
            r["gain_ci95_low"], r["gain_ci95_high"] = np.percentile(d, [2.5, 97.5])
            m = ~in_train
            idx = np.where(m)[0]
            d2 = np.array([mf1(yt[idx[b]], p[idx[b]]) - mf1(yt[idx[b]], base[idx[b]])
                           for b in (rng.randint(0, len(idx), len(idx)) for _ in range(N_BOOT))])
            r["gain_no_overlap_ci95_low"], r["gain_no_overlap_ci95_high"] = np.percentile(d2, [2.5, 97.5])
        rows.append(r)
        full[name] = {"overall": s,
                      "per_class": classification_report(yt, p, labels=IDS, target_names=cfg.LABELS,
                                                         output_dict=True, zero_division=0)}
        pd.DataFrame(confusion(yt, p), index=cfg.LABELS, columns=cfg.LABELS).to_csv(
            OUT / f"stage2_{name}_test_confusion_matrix.csv", encoding="utf-8-sig")
        if name.startswith(("A_", "B_")):
            df = pd.DataFrame({"row_id": row_ids, "true_id": yt, "pred_id": p,
                               "correct": (p == yt).astype(int)})
            for i in IDS:
                df[f"prob_{i}"] = P[:, i]
            df.to_csv(cfg.PREDICTIONS_DIR / f"stage2_{name}_test_predictions.csv", index=False)

    res = pd.DataFrame(rows).round(4)
    res.to_csv(OUT / "stage2_final_test_results.csv", index=False)
    save_json(full, OUT / "stage2_final_test_metrics.json")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", None)
    print("\n" + "=" * 120 + "\nSTAGE 2 FINAL TEST RESULTS (pre-registered; primary metric: macro_f1)\n" + "=" * 120)
    print(res[["method", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]].to_string(index=False))
    print("\nPaired comparison vs BanglaBERT (all test rows) and secondary subsets:")
    print(res[["method", "gain_vs_banglabert", "gain_ci95_low", "gain_ci95_high",
               "macro_f1_no_text_overlap", "macro_f1_text_overlap",
               "gain_no_overlap_ci95_low", "gain_no_overlap_ci95_high"]].to_string(index=False))
    print("\nPer-class F1 on test:")
    print(pd.DataFrame({n: per_class_f1(yt, P.argmax(1)) for n, P in probs.items()},
                       index=cfg.LABELS).round(3).to_string())
    print(f"\nSaved to {OUT} and {cfg.PREDICTIONS_DIR}. Test evaluation is now LOCKED.")


if __name__ == "__main__":
    main()