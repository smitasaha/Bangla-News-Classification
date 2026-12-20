# src/fusion_cv.py
"""
Stage 2B: feature-level fusion experiment on VALIDATION features only (grouped 5-fold CV).
  python src\\fusion_cv.py
The test set is never loaded.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from configs import config as cfg          # noqa: E402
from utils import text_key, set_seed       # noqa: E402

MODELS = list(cfg.MODELS)
FEAT = cfg.RESULTS_DIR / "features"
OUT = cfg.METRICS_DIR
C_NUM = len(cfg.LABELS)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEED = cfg.SEED
LR_GRID = [0.001, 0.01]
MLP_EPOCHS = 30
N_BOOT = 2000


# ------------------------------------------------------------------ metrics
def mf1(y, p):
    cm = np.bincount(y * C_NUM + p, minlength=C_NUM ** 2).reshape(C_NUM, C_NUM)
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    d = 2 * tp + fp + fn
    return float(np.mean(np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)))


def per_class_f1(y, p):
    cm = np.bincount(y * C_NUM + p, minlength=C_NUM ** 2).reshape(C_NUM, C_NUM)
    tp = np.diag(cm); d = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)


def wf1(y, p):
    pc, sup = per_class_f1(y, p), np.bincount(y, minlength=C_NUM)
    return float((pc * sup).sum() / sup.sum())


# ------------------------------------------------------------------ data
def load():
    D = {k: {n: np.load(FEAT / f"{k}_validation_{n}.npy")
             for n in ("cls", "mean", "logits", "row_ids", "labels")} for k in MODELS}
    ref = D[MODELS[0]]
    for k in MODELS:
        for n in ("cls", "mean", "logits"):
            assert np.isfinite(D[k][n]).all(), f"non-finite values in {k}/{n}"
        assert (D[k]["row_ids"] == ref["row_ids"]).all(), f"row_id mismatch: {k}"
        assert (D[k]["labels"] == ref["labels"]).all(), f"label mismatch: {k}"
    print("integrity: all features finite, row_ids and labels aligned across models")
    df = pd.read_csv(cfg.PROCESSED_FILES["validation"], encoding="utf-8-sig",
                     usecols=["row_id", cfg.TEXT_COLUMN])
    assert (df["row_id"].values == ref["row_ids"]).all(), "feature order != processed CSV order"
    groups = pd.factorize(df[cfg.TEXT_COLUMN].map(text_key))[0]
    return D, ref["labels"].astype(np.int64), groups


# ------------------------------------------------------------------ heads
def fit_lr(Xtr, ytr, Xte, C):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=C, max_iter=200, class_weight="balanced")
    clf.fit(sc.transform(Xtr), ytr)
    assert list(clf.classes_) == list(range(C_NUM))
    return clf.predict_proba(sc.transform(Xte))


def fit_mlp(Xtr, ytr, Xte, seed):
    torch.manual_seed(seed)
    sc = StandardScaler().fit(Xtr)
    xt = torch.tensor(sc.transform(Xtr), dtype=torch.float32, device=DEV)
    yt = torch.tensor(ytr, dtype=torch.long, device=DEV)
    xe = torch.tensor(sc.transform(Xte), dtype=torch.float32, device=DEV)
    cnt = np.bincount(ytr, minlength=C_NUM)
    w = torch.tensor(len(ytr) / (C_NUM * cnt), dtype=torch.float32, device=DEV)
    net = nn.Sequential(nn.Linear(xt.shape[1], 512), nn.BatchNorm1d(512), nn.GELU(),
                        nn.Dropout(0.4), nn.Linear(512, C_NUM)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    steps = MLP_EPOCHS * int(np.ceil(len(yt) / 256))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for _ in range(MLP_EPOCHS):
        net.train()
        perm = torch.randperm(len(yt), device=DEV)
        for i in range(0, len(yt), 256):
            idx = perm[i:i + 256]
            if len(idx) < 2:
                continue
            loss = F.cross_entropy(net(xt[idx]), yt[idx], weight=w)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    with torch.no_grad():
        return torch.softmax(net(xe), dim=1).cpu().numpy()


# ------------------------------------------------------------------ main
def main():
    set_seed(SEED)
    D, y, groups = load()
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(y, y, groups))
    print(f"rows={len(y):,} groups={groups.max() + 1:,} | folds: {[len(te) for _, te in folds]}")

    feats = {"mean": np.concatenate([D[k]["mean"] for k in MODELS], 1),
             "cls": np.concatenate([D[k]["cls"] for k in MODELS], 1)}
    feats["cls+mean"] = np.concatenate([feats["cls"], feats["mean"]], 1)
    feats["logits27"] = np.concatenate([D[k]["logits"] for k in MODELS], 1)

    oof = {}
    for k in MODELS:                                           # single-model baselines
        oof[f"single_{k}"] = softmax(D[k]["logits"], axis=1)
    singles = {k: mf1(y, oof[f"single_{k}"].argmax(1)) for k in MODELS}
    best_single = max(singles, key=singles.get)
    top2 = sorted(singles, key=singles.get, reverse=True)[:2]
    oof["avg_all3"] = np.mean([oof[f"single_{k}"] for k in MODELS], axis=0)
    oof[f"avg_top2({'+'.join(top2)})"] = np.mean([oof[f"single_{k}"] for k in top2], axis=0)
    print("best single model (validation macro-F1):", best_single, round(singles[best_single], 4))

    plan = [("LR_logits27_C1", "logits27", lambda a, b, c: fit_lr(a, b, c, 1.0))]
    for fn in ("mean", "cls", "cls+mean"):
        for C in LR_GRID:
            plan.append((f"LR_{fn}_C{C}", fn, lambda a, b, c, C=C: fit_lr(a, b, c, C)))
    for fn in ("mean", "cls+mean"):
        plan.append((f"MLP_{fn}", fn, lambda a, b, c: fit_mlp(a, b, c, SEED)))

    for name, fn, fitter in plan:
        t0 = time.time()
        P = np.zeros((len(y), C_NUM), np.float32)
        for tr, te in folds:
            P[te] = fitter(feats[fn][tr], y[tr], feats[fn][te])
        oof[name] = P
        print(f"  {name:<28} macro-F1={mf1(y, P.argmax(1)):.4f}  ({time.time() - t0:.0f}s)", flush=True)

    # ---------------- evaluation ----------------
    rng = np.random.RandomState(SEED)
    boots = [rng.randint(0, len(y), len(y)) for _ in range(N_BOOT)]
    base_pred = oof[f"single_{best_single}"].argmax(1)
    rows, pc_rows = [], []
    for name, P in oof.items():
        p = P.argmax(1)
        fold_f1 = [mf1(y[te], p[te]) for _, te in folds]
        base_fold = [mf1(y[te], base_pred[te]) for _, te in folds]
        r = {"method": name, "macro_f1": mf1(y, p), "accuracy": float((p == y).mean()),
             "weighted_f1": wf1(y, p), "fold_macro_f1_mean": np.mean(fold_f1),
             "fold_macro_f1_std": np.std(fold_f1),
             "gain_vs_best_single": mf1(y, p) - mf1(y, base_pred),
             "folds_better_than_best_single": int(sum(a > b for a, b in zip(fold_f1, base_fold)))}
        if name != f"single_{best_single}":
            d = np.array([mf1(y[b], p[b]) - mf1(y[b], base_pred[b]) for b in boots])
            r["gain_ci95_low"], r["gain_ci95_high"] = np.percentile(d, [2.5, 97.5])
        rows.append(r)
        pc_rows.append(pd.Series(per_class_f1(y, p), index=cfg.LABELS, name=name))

    res = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).round(4)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", None)
    print("\n" + "=" * 120 + "\nVALIDATION CV RESULTS (sorted by pooled out-of-fold macro-F1)\n" + "=" * 120)
    print(res.to_string(index=False))
    print("\nPer-class F1 (pooled OOF), top 5 methods:")
    top = res["method"].head(5).tolist()
    print(pd.DataFrame(pc_rows).loc[top].T.round(3).to_string())

    res.to_csv(OUT / "fusion_cv_results.csv", index=False)
    pd.DataFrame(pc_rows).round(4).to_csv(OUT / "fusion_cv_per_class_f1.csv", encoding="utf-8-sig")
    np.savez_compressed(OUT / "fusion_cv_oof_probs.npz", y=y, groups=groups, **{k: v for k, v in oof.items()})
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()