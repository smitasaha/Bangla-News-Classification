# src/extract_features.py
"""
Stage 2A: extract frozen features from each fine-tuned model.
  python src\\extract_features.py                      (validation, all models)
  python src\\extract_features.py --splits test        (ONLY for the final evaluation, later)
Saves to results\\features\\<model>_<split>_{cls,mean,logits}.npy  (+ row_ids/labels)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from configs import config as cfg                                   # noqa: E402
from data_loader import get_dataset, get_tokenizer, get_collator    # noqa: E402

FEAT_DIR = cfg.RESULTS_DIR / "features"


@torch.inference_mode()
def extract(model, ds, collator, bs=16):
    n, d = len(ds), model.config.hidden_size
    cls = np.zeros((n, d), np.float32)
    mean = np.zeros((n, d), np.float32)
    logits = np.zeros((n, len(cfg.LABELS)), np.float32)
    order = np.argsort(np.diff(ds.offsets))          # same ordering as evaluate.py
    for s in tqdm(range(0, n, bs), desc="extract", unit="batch"):
        idx = order[s:s + bs]
        batch = collator([ds[int(i)] for i in idx])
        batch.pop("labels")
        batch = {k: v.to("cuda") for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(**batch, output_hidden_states=True)
        h = out.hidden_states[-1].float()                       # (B, L, d) last encoder layer
        m = batch["attention_mask"].unsqueeze(-1).float()
        cls[idx] = h[:, 0].cpu().numpy()
        mean[idx] = ((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy()
        logits[idx] = out.logits.float().cpu().numpy()
    return cls, mean, logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(cfg.MODELS), choices=list(cfg.MODELS))
    ap.add_argument("--splits", nargs="+", default=["validation"], choices=["validation", "test"])
    args = ap.parse_args()
    FEAT_DIR.mkdir(parents=True, exist_ok=True)

    for key in args.models:
        best_dir = cfg.MODELS[key]["output_dir"] / "best_model"
        tok = get_tokenizer(key)
        model = AutoModelForSequenceClassification.from_pretrained(best_dir).to("cuda").eval()
        for split in args.splits:
            ds = get_dataset(key, split, tok=tok)
            cls, mean, logits = extract(model, ds, get_collator(tok))
            for name, arr in (("cls", cls), ("mean", mean), ("logits", logits)):
                np.save(FEAT_DIR / f"{key}_{split}_{name}.npy", arr)
            np.save(FEAT_DIR / f"{key}_{split}_row_ids.npy", ds.row_ids)
            np.save(FEAT_DIR / f"{key}_{split}_labels.npy", ds.labels)

            # integrity check against the Stage 1 logits
            saved = np.load(cfg.PREDICTIONS_DIR / f"{key}_{split}_logits.npy")
            agree = (saved.argmax(1) == logits.argmax(1)).mean()
            print(f"\n{key}/{split}: cls{cls.shape} mean{mean.shape} logits{logits.shape}")
            print(f"  vs Stage-1 logits: max|diff|={np.abs(saved - logits).max():.4f} | "
                  f"argmax agreement={100 * agree:.2f}%")
            print(f"  any NaN/inf: {not np.isfinite(np.concatenate([cls, mean], 1)).all() is False}")
        del model
        torch.cuda.empty_cache()
    print(f"\nSaved to {FEAT_DIR}")


if __name__ == "__main__":
    main()