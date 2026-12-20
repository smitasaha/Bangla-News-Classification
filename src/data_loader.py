# src/data_loader.py
"""
Step 4: tokenization with on-disk cache + torch Dataset + dynamic-padding collator.

Run `python src\\data_loader.py` to build all caches and run sanity checks.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import AutoTokenizer, DataCollatorWithPadding

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from configs import config as cfg                                           # noqa: E402
from utils import file_sha256, save_json, load_json                         # noqa: E402
from preprocessing import make_text_processor, PREPROCESS_VERSION           # noqa: E402  # <-- CHANGED


class TokenizedDataset(Dataset):
    """Stores all token ids in one flat int32 array (no padding). Padding is done per batch."""

    def __init__(self, ids, offsets, labels, row_ids):
        self.ids, self.offsets, self.labels, self.row_ids = ids, offsets, labels, row_ids

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = self.ids[self.offsets[i]:self.offsets[i + 1]]
        return {"input_ids": x.astype(np.int64).tolist(),
                "attention_mask": [1] * len(x),
                "labels": int(self.labels[i])}


def get_tokenizer(model_key):
    return AutoTokenizer.from_pretrained(cfg.MODELS[model_key]["checkpoint"])


def get_collator(tok):
    # pad_to_multiple_of=8 is friendlier to GPU tensor cores under BF16
    return DataCollatorWithPadding(tok, pad_to_multiple_of=8)


def _paths(model_key, split, max_length):
    stem = f"{model_key}_{split}_L{max_length}"
    return cfg.CACHE_DIR / f"{stem}.npz", cfg.CACHE_DIR / f"{stem}.json"


def _expected_meta(model_key, split, max_length, tok):
    m = cfg.MODELS[model_key]
    return {"model_key": model_key, "checkpoint": m["checkpoint"], "split": split,
            "max_length": max_length,
            "normalizer": bool(m.get("use_csebuetnlp_normalizer")),
            "vocab_size": len(tok),
            "preprocessing": PREPROCESS_VERSION,                            # <-- CHANGED
            "csv_sha256": file_sha256(cfg.PROCESSED_FILES[split])}


def build_cache(model_key, split, max_length, tok, meta, batch=256):
    T = cfg.TEXT_COLUMN
    df = pd.read_csv(cfg.PROCESSED_FILES[split], encoding="utf-8-sig",
                     usecols=["row_id", T, "label_id"], dtype={T: str})
    process = make_text_processor(cfg.MODELS[model_key])
    texts = df[T].tolist()
    ids_list, n_empty = [], 0
    for i in tqdm(range(0, len(texts), batch), desc=f"tokenize {model_key}/{split}", unit="batch"):
        chunk = [process(t) for t in texts[i:i + batch]]
        n_empty += sum(1 for t in chunk if t == "")
        enc = tok(chunk, add_special_tokens=True, truncation=True,
                  max_length=max_length, padding=False)
        ids_list.extend(np.asarray(x, dtype=np.int32) for x in enc["input_ids"])

    lengths = np.array([len(x) for x in ids_list], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    cfg.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    npz, jpath = _paths(model_key, split, max_length)
    np.savez(npz, ids=np.concatenate(ids_list), offsets=offsets,
             labels=df["label_id"].values.astype(np.int64),
             row_ids=df["row_id"].values.astype(np.int64))
    save_json({**meta, "n_rows": len(df), "n_empty_after_processing": n_empty}, jpath)  # written last


def get_dataset(model_key, split, max_length=None, tok=None, rebuild=False):
    max_length = max_length or cfg.MAX_LENGTH
    if max_length is None:
        raise ValueError("Set MAX_LENGTH in configs/config.py")
    if max_length > 512:
        raise ValueError("All three models support at most 512 positions.")
    tok = tok or get_tokenizer(model_key)
    meta = _expected_meta(model_key, split, max_length, tok)
    npz, jpath = _paths(model_key, split, max_length)

    valid = False
    if not rebuild and npz.exists() and jpath.exists():
        saved = load_json(jpath)
        valid = all(saved.get(k) == v for k, v in meta.items())
    if not valid:
        build_cache(model_key, split, max_length, tok, meta)

    z = np.load(npz)
    return TokenizedDataset(z["ids"], z["offsets"], z["labels"], z["row_ids"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(cfg.MODELS))
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    print(f"MAX_LENGTH = {cfg.MAX_LENGTH}")
    for key in args.models:
        tok = get_tokenizer(key)
        print(f"\n=== {key} ({cfg.MODELS[key]['checkpoint']}) ===")
        for split in args.splits:
            t0 = time.time()
            ds = get_dataset(key, split, tok=tok, rebuild=args.rebuild)
            lens = np.diff(ds.offsets)
            print(f"{split:<11} n={len(ds):>6,}  mean_len={lens.mean():6.1f}  "
                  f"at_cap={100 * (lens >= cfg.MAX_LENGTH).mean():5.1f}%  ({time.time() - t0:.0f}s)")

        # ---- sanity checks on validation ----
        ds = get_dataset(key, "validation", tok=tok)
        batch = get_collator(tok)([ds[i] for i in range(4)])
        print("collated batch:", {k: (tuple(v.shape), str(v.dtype)) for k, v in batch.items()})
        ex = ds[int(np.argmax(np.diff(ds.offsets)))]             # longest (truncated) example
        print("longest example: len =", len(ex["input_ids"]),
              "| first/last tokens:", tok.convert_ids_to_tokens([ex["input_ids"][0], ex["input_ids"][-1]]))
        print("decoded start   :", tok.decode(ds[0]["input_ids"])[:150])
        print("label of ex 0   :", ds[0]["labels"], "->", cfg.ID2LABEL[ds[0]["labels"]])

    tr = get_dataset(args.models[0], "train", tok=get_tokenizer(args.models[0]))
    print("\ntrain label counts by id:", np.bincount(tr.labels, minlength=9).tolist())


if __name__ == "__main__":
    main()