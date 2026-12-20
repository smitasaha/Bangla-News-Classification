# src/fusion_learning_curve.py
"""
Learning curve of the fusion head (logistic regression on 2,304-d mean-pooled features)
vs number of fitting articles. VALIDATION features only; the test set is never loaded.
  python src\\fusion_learning_curve.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from configs import config as cfg          # noqa: E402
from utils import text_key                 # noqa: E402

MODELS = list(cfg.MODELS)
FEAT = cfg.RESULTS_DIR / "features"
C_NUM = len(cfg.LABELS)
SEED = cfg.SEED
FRACS = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]


def mf1(y, p):
    cm = np.bincount(y * C_NUM + p, minlength=C_NUM ** 2).reshape(C_NUM, C_NUM)
    tp = np.diag(cm); d = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return float(np.mean(np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)))


X = np.concatenate([np.load(FEAT / f"{k}_validation_mean.npy") for k in MODELS], axis=1)
y = np.load(FEAT / f"{MODELS[0]}_validation_labels.npy").astype(np.int64)
rid = np.load(FEAT / f"{MODELS[0]}_validation_row_ids.npy")
df = pd.read_csv(cfg.PROCESSED_FILES["validation"], encoding="utf-8-sig", usecols=["row_id", cfg.TEXT_COLUMN])
assert (df["row_id"].values == rid).all() and np.isfinite(X).all()
groups = pd.factorize(df[cfg.TEXT_COLUMN].map(text_key))[0]
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, groups))

rows = []
for fi, (tr, te) in enumerate(folds):
    for f in FRACS:
        idx = tr if f >= 1.0 else train_test_split(tr, train_size=f, stratify=y[tr], random_state=SEED + fi)[0]
        sc = StandardScaler().fit(X[idx])
        clf = LogisticRegression(C=0.001, max_iter=200, class_weight="balanced").fit(sc.transform(X[idx]), y[idx])
        rows.append({"fold": fi, "fraction": f, "n_fit": len(idx),
                     "fit_macro_f1": mf1(y[idx], clf.predict(sc.transform(X[idx]))),
                     "heldout_macro_f1": mf1(y[te], clf.predict(sc.transform(X[te])))})
    print(f"fold {fi + 1}/5 done", flush=True)

res = pd.DataFrame(rows)
g = res.groupby("fraction").agg(n_fit=("n_fit", "mean"),
                                fit_mean=("fit_macro_f1", "mean"), fit_std=("fit_macro_f1", "std"),
                                held_mean=("heldout_macro_f1", "mean"), held_std=("heldout_macro_f1", "std")).reset_index()
cfg.METRICS_DIR.mkdir(parents=True, exist_ok=True); cfg.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
g.round(4).to_csv(cfg.METRICS_DIR / "fusion_learning_curve.csv", index=False)
pd.set_option("display.width", 200)
print(g.round(4).to_string(index=False))

best_single = mf1(y, np.load(FEAT / "banglabert_validation_logits.npy").argmax(1))
fig, ax = plt.subplots(figsize=(8, 5.5), dpi=300, facecolor="white")
ax.set_facecolor("white")
ax.plot(g["n_fit"], g["fit_mean"], "o-", color="#9aa5b1", label="Fitting data (training score)")
ax.fill_between(g["n_fit"], g["fit_mean"] - g["fit_std"], g["fit_mean"] + g["fit_std"], color="#9aa5b1", alpha=0.25)
ax.plot(g["n_fit"], g["held_mean"], "o-", color="#1f6f8b", label="Held-out fold (cross-validation score)")
ax.fill_between(g["n_fit"], g["held_mean"] - g["held_std"], g["held_mean"] + g["held_std"], color="#1f6f8b", alpha=0.25)
ax.axhline(best_single, ls="--", color="#b45309", lw=1.2, label=f"BanglaBERT alone, validation ({best_single:.4f})")
ax.set_xlabel("Number of articles used to fit the head")
ax.set_ylabel("Macro-F1")
ax.set_title("Learning Curve of the Fusion Head (validation, 5-fold grouped CV)", fontsize=12, loc="left")
ax.yaxis.grid(True, color="#e3e3e3"); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(loc="lower right", frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(cfg.PLOTS_DIR / "fusion_learning_curve.png", facecolor="white")
print(f"\nSaved {cfg.PLOTS_DIR / 'fusion_learning_curve.png'}")