# src/utils.py
import hashlib
import json
import os
import random
import re
import unicodedata
from pathlib import Path

import pandas as pd


def read_csv_robust(path, encodings=("utf-8-sig", "utf-8", "utf-16")):
    """Read a CSV as strings, trying several encodings. Returns (df, encoding)."""
    last_err = None
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc, dtype=str), enc
        except UnicodeDecodeError as err:
            last_err = err
    raise last_err


def normalize_text(s: str) -> str:
    """NFC + collapse whitespace. Used ONLY for duplicate/overlap detection."""
    s = unicodedata.normalize("NFC", s)
    return re.sub(r"\s+", " ", s).strip()


def text_key(s: str) -> str:
    return hashlib.md5(normalize_text(s).encode("utf-8")).hexdigest()


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed: int = 42):
    """Seed Python, NumPy and PyTorch (imports lazily so this file loads without torch)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass