# src/ensemble_model.py
"""
Self-contained Stage 2 ensemble (Method B): raw text -> 9-class probabilities.
  python src\\ensemble_model.py --verify          (packages + checks on 600 VALIDATION rows; test is never loaded)
Usage elsewhere:
  from ensemble_model import EnsembleB
  ens = EnsembleB();  probs = ens.predict_proba(list_of_raw_texts)   # shape (n, 9), label-ID order
"""
import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from configs import config as cfg                                   # noqa: E402
from data_loader import get_tokenizer, get_collator                 # noqa: E402
from preprocessing import make_text_processor, PREPROCESS_VERSION   # noqa: E402
from utils import save_json, file_sha256                            # noqa: E402

MODELS = list(cfg.MODELS)                       # feature order: banglabert, mbert, xlm_roberta
HEAD_FILE = cfg.MODELS_DIR / "stage2_methodB_lr.joblib"
PACK_DIR = cfg.MODELS_DIR / "ensemble_methodB"


class EnsembleB:
    def __init__(self, device="cuda", max_length=None):
        self.device = device
        self.max_length = max_length or cfg.MAX_LENGTH
        head = joblib.load(HEAD_FILE)
        assert head["models"] == MODELS, f"head was fitted with model order {head['models']}"
        self.scaler, self.clf = head["scaler"], head["clf"]
        self.tok, self.proc, self.net = {}, {}, {}
        for k in MODELS:
            self.tok[k] = get_tokenizer(k)
            self.proc[k] = make_text_processor(cfg.MODELS[k])
            self.net[k] = AutoModelForSequenceClassification.from_pretrained(
                cfg.MODELS[k]["output_dir"] / "best_model").to(device).eval()

    @torch.inference_mode()
    def features(self, key, texts, bs=16, progress=False):
        """Mean-pooled last-layer features (n, 768), same recipe as extract_features.py."""
        tok, net = self.tok[key], self.net[key]
        clean = [self.proc[key](t) for t in texts]
        enc = tok(clean, add_special_tokens=True, truncation=True,
                  max_length=self.max_length, padding=False)
        items = [{"input_ids": ids, "attention_mask": [1] * len(ids)} for ids in enc["input_ids"]]
        order = np.argsort([len(x["input_ids"]) for x in items])
        out = np.zeros((len(items), net.config.hidden_size), np.float32)
        col = get_collator(tok)
        rng = range(0, len(order), bs)
        for s in (tqdm(rng, desc=f"features {key}", unit="batch") if progress else rng):
            idx = order[s:s + bs]
            b = {k: v.to(self.device) for k, v in col([items[int(i)] for i in idx]).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = net(**b, output_hidden_states=True).hidden_states[-1].float()
            m = b["attention_mask"].unsqueeze(-1).float()
            out[idx] = ((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy()
        return out

    def predict_proba(self, texts, bs=16, progress=False):
        X = np.concatenate([self.features(k, texts, bs, progress) for k in MODELS], axis=1)
        return self.clf.predict_proba(self.scaler.transform(X))

    def predict(self, texts, **kw):
        return self.predict_proba(texts, **kw).argmax(1)


def package():
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(HEAD_FILE, PACK_DIR / "head_scaler_logreg.joblib")
    components = {}
    for k in MODELS:
        d = cfg.MODELS[k]["output_dir"] / "best_model"
        components[k] = {"path": str(d), "checkpoint": cfg.MODELS[k]["checkpoint"],
                         "weights_sha256": file_sha256(d / "model.safetensors") if (d / "model.safetensors").exists() else None}
    save_json({
        "name": "Stage 2 Method B: feature-level ensemble",
        "created": datetime.now().isoformat(timespec="seconds"),
        "assembly": "text -> per-model preprocessing -> per-model tokenizer (truncate to max_length) -> "
                    "last-layer hidden states, attention-masked mean -> concatenate in 'model_order' -> "
                    "StandardScaler -> LogisticRegression(C=0.001, balanced) -> 9 probabilities",
        "model_order": MODELS, "feature_dim_per_model": 768, "total_feature_dim": 768 * len(MODELS),
        "max_length": cfg.MAX_LENGTH, "preprocessing_version": PREPROCESS_VERSION,
        "label2id": cfg.LABEL2ID, "head_fitted_on": "all 10,468 processed validation rows",
        "head_file_sha256": file_sha256(HEAD_FILE), "components": components,
        "test_macro_f1_stage2": 0.9008, "test_macro_f1_banglabert": 0.8940,
        "load_with": "from ensemble_model import EnsembleB; EnsembleB().predict_proba(texts)",
    }, PACK_DIR / "ensemble_config.json")
    (PACK_DIR / "README.txt").write_text(
        "Ensemble = three fine-tuned encoders (paths in ensemble_config.json) + head_scaler_logreg.joblib.\n"
        "The encoders are NOT duplicated here. Do not move or delete models\\<model>\\best_model.\n"
        "Keep the same preprocessing version, max_length and model order.\n", encoding="utf-8")
    print(f"Packaged to {PACK_DIR}")


def verify(n=600):
    df = pd.read_csv(cfg.PROCESSED_FILES["validation"], encoding="utf-8-sig",
                     usecols=["row_id", cfg.TEXT_COLUMN, "label_id"]).iloc[:n]
    ens = EnsembleB()
    probs = ens.predict_proba(df[cfg.TEXT_COLUMN].tolist(), progress=True)

    saved = [np.load(cfg.RESULTS_DIR / "features" / f"{k}_validation_mean.npy")[:n] for k in MODELS]
    ref = ens.clf.predict_proba(ens.scaler.transform(np.concatenate(saved, 1)))
    feat_diff = [float(np.abs(ens.features(k, df[cfg.TEXT_COLUMN].tolist()[:200]) - saved[i][:200]).max())
                 for i, k in enumerate(MODELS)]
    agree = (probs.argmax(1) == ref.argmax(1)).mean()
    print(f"\nend-to-end vs saved-feature predictions on {n} validation rows: argmax agreement = {100 * agree:.2f}%")
    print(f"max |probability difference| = {np.abs(probs - ref).max():.5f}")
    print(f"max feature difference (first 200 rows) per model: {dict(zip(MODELS, np.round(feat_diff, 4)))}")
    print(f"accuracy on these rows (head was FITTED on validation, so this is not a performance estimate): "
          f"{(probs.argmax(1) == df['label_id'].values).mean():.4f}")
    assert agree >= 0.995, "end-to-end ensemble does not reproduce the saved features: do not use it"
    print("VERIFIED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    package()
    if a.verify:
        verify()