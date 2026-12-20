# src/evaluate.py
"""
python src\\evaluate.py --model banglabert --split validation
python src\\evaluate.py --model banglabert --split test      (run ONCE per model, after training is final)
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from configs import config as cfg                                   # noqa: E402
from utils import save_json                                         # noqa: E402
from data_loader import get_dataset, get_tokenizer, get_collator    # noqa: E402

IDS = list(range(len(cfg.LABELS)))


def summarize(y, p):
    mp, mr, mf, _ = precision_recall_fscore_support(y, p, labels=IDS, average="macro", zero_division=0)
    return {"n": int(len(y)), "accuracy": float(accuracy_score(y, p)),
            "macro_precision": float(mp), "macro_recall": float(mr), "macro_f1": float(mf),
            "weighted_f1": float(f1_score(y, p, labels=IDS, average="weighted", zero_division=0))}


@torch.inference_mode()
def predict_logits(model, ds, collator, bs=16):
    order = np.argsort(np.diff(ds.offsets))            # length-sorted for speed; order restored below
    out = np.zeros((len(ds), len(IDS)), dtype=np.float32)
    for s in tqdm(range(0, len(order), bs), desc="predict", unit="batch"):
        idx = order[s:s + bs]
        batch = collator([ds[int(i)] for i in idx])
        batch.pop("labels")
        batch = {k: v.to("cuda") for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**batch).logits
        out[idx] = logits.float().cpu().numpy()
    return out


def plot_cm(cm, path, title):
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(IDS); ax.set_yticks(IDS)
    ax.set_xticklabels(IDS); ax.set_yticklabels([f"{i}: {cfg.LABELS[i][:26]}" for i in IDS])
    ax.set_xlabel("predicted class id"); ax.set_ylabel("true class")
    for i in IDS:
        for j in IDS:
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_title(title + " (colour = row-normalised, numbers = counts)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(cfg.MODELS))
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    args = ap.parse_args()
    key, split = args.model, args.split

    best_dir = cfg.MODELS[key]["output_dir"] / "best_model"
    if not best_dir.exists():
        sys.exit(f"[ERROR] {best_dir} not found. Train first.")
    for d in (cfg.METRICS_DIR, cfg.PLOTS_DIR, cfg.PREDICTIONS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    tok = get_tokenizer(key)
    ds = get_dataset(key, split, tok=tok)
    model = AutoModelForSequenceClassification.from_pretrained(best_dir).to("cuda").eval()
    assert model.config.num_labels == len(IDS)

    logits = predict_logits(model, ds, get_collator(tok))
    probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    y, p = ds.labels, logits.argmax(axis=1)

    res = {"model": key, "split": split, "overall": summarize(y, p)}
    if split == "test":   # SECONDARY analysis only; never used for any decision
        flag = pd.read_csv(cfg.PROCESSED_FILES["test"], encoding="utf-8-sig", usecols=["row_id", "text_in_train"])
        assert (flag["row_id"].values == ds.row_ids).all(), "row order mismatch"
        m = ~flag["text_in_train"].values.astype(bool)
        res["secondary_test_rows_without_text_in_train"] = summarize(y[m], p[m])
        res["secondary_test_rows_with_text_in_train"] = summarize(y[~m], p[~m])

    names = [cfg.LABELS[i] for i in IDS]
    rep = classification_report(y, p, labels=IDS, target_names=names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y, p, labels=IDS)
    res["per_class"] = rep

    save_json(res, cfg.METRICS_DIR / f"{key}_{split}_metrics.json")
    (cfg.METRICS_DIR / f"{key}_{split}_classification_report.txt").write_text(
        classification_report(y, p, labels=IDS, target_names=names, digits=4, zero_division=0), encoding="utf-8")
    pd.DataFrame(cm, index=names, columns=names).to_csv(
        cfg.METRICS_DIR / f"{key}_{split}_confusion_matrix.csv", encoding="utf-8-sig")
    plot_cm(cm, cfg.PLOTS_DIR / f"{key}_{split}_confusion_matrix.png", f"{key} / {split}")

    pred = pd.DataFrame({"row_id": ds.row_ids, "true_id": y, "pred_id": p,
                         "true_label": [cfg.LABELS[i] for i in y], "pred_label": [cfg.LABELS[i] for i in p],
                         "correct": (y == p).astype(int)})
    for i in IDS:
        pred[f"prob_{i}"] = probs[:, i]
    pred.to_csv(cfg.PREDICTIONS_DIR / f"{key}_{split}_predictions.csv", index=False, encoding="utf-8-sig")
    np.save(cfg.PREDICTIONS_DIR / f"{key}_{split}_logits.npy", logits)

    print(f"\n=== {key} / {split} ===")
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in res["overall"].items()})
    print((cfg.METRICS_DIR / f"{key}_{split}_classification_report.txt").read_text(encoding="utf-8"))
    if split == "test":
        for k in ("secondary_test_rows_without_text_in_train", "secondary_test_rows_with_text_in_train"):
            print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in res[k].items()})
    print(f"Saved to {cfg.METRICS_DIR}, {cfg.PLOTS_DIR}, {cfg.PREDICTIONS_DIR}")


if __name__ == "__main__":
    main()