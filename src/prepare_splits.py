# src/prepare_splits.py
"""
Step 2: Apply Data Policy A and write processed splits.

Policy A
  train      : drop exact duplicates (same normalized text AND same label), keep first.
  validation : drop exact duplicates, then drop rows whose text appears in train.
  test       : all rows kept, original order. Adds row_id + text_in_train flag only.
               (flag is for a SECONDARY analysis; never used for any decision)

Raw CSVs are never modified. Every removed row is logged in a manifest.
"""
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from configs import config as cfg                                   # noqa: E402
from utils import (read_csv_robust, normalize_text, text_key,       # noqa: E402
                   file_sha256, save_json)

T, L = cfg.TEXT_COLUMN, cfg.LABEL_COLUMN
manifest_parts = []


def load_raw(name: str) -> pd.DataFrame:
    path = Path(cfg.SPLIT_FILES[name])
    if not path.exists():
        sys.exit(f"[ERROR] Missing file: {path}")
    df, _ = read_csv_robust(path, cfg.CSV_ENCODING_CANDIDATES)
    df = df[[T, L]].copy()
    df.insert(0, "row_id", df.index.astype(int))      # 0-based row index in the raw CSV
    df[L] = df[L].str.strip()                         # label whitespace only (mapping consistency)
    txt = df[T].fillna("")
    df["_key"] = txt.map(text_key)
    df["_empty"] = txt.map(normalize_text) == ""
    return df


def log_removed(removed: pd.DataFrame, split: str, reason: str):
    if len(removed):
        manifest_parts.append(pd.DataFrame({
            "split": split, "row_id": removed["row_id"].values,
            "reason": reason, "text_hash": removed["_key"].values,
        }))


def add_label_ids(df: pd.DataFrame, name: str) -> pd.DataFrame:
    unknown = sorted(set(df[L].dropna()) - set(cfg.LABEL2ID))
    if unknown:
        sys.exit(f"[ERROR] {name}: labels not in cfg.LABELS: {unknown}")
    df = df.copy()
    df["label_id"] = df[L].map(cfg.LABEL2ID).astype(int)
    return df


def main():
    cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cfg.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    raw = {n: load_raw(n) for n in ("train", "validation", "test")}
    n_raw = {n: len(d) for n, d in raw.items()}

    # ---------------- TRAIN ----------------
    tr = raw["train"]
    bad = tr["_empty"] | tr[L].isna()
    log_removed(tr[bad], "train", "empty_text_or_label")
    tr = tr[~bad]
    dup = tr.duplicated(["_key", L], keep="first")
    log_removed(tr[dup], "train", "exact_duplicate")
    tr = tr[~dup]
    train_keys = set(tr["_key"])

    # ---------------- VALIDATION ----------------
    va = raw["validation"]
    bad = va["_empty"] | va[L].isna()
    log_removed(va[bad], "validation", "empty_text_or_label")
    va = va[~bad]
    dup = va.duplicated(["_key", L], keep="first")
    log_removed(va[dup], "validation", "exact_duplicate")
    va = va[~dup]
    in_tr = va["_key"].isin(train_keys)
    log_removed(va[in_tr], "validation", "text_in_train")
    va = va[~in_tr]

    # ---------------- TEST (untouched) ----------------
    te = raw["test"].copy()
    if te["_empty"].any() or te[L].isna().any():
        sys.exit("[ERROR] Test file has empty text/labels. Test must stay untouched; tell me.")
    te["text_in_train"] = te["_key"].isin(train_keys)

    # ---------------- label ids + sanity checks ----------------
    tr, va, te = (add_label_ids(d, n) for d, n in ((tr, "train"), (va, "validation"), (te, "test")))
    assert not (set(tr["_key"]) & set(va["_key"])), "train/validation text overlap remains!"
    assert len(te) == n_raw["test"], "test row count changed!"
    assert te["row_id"].tolist() == list(range(n_raw["test"])), "test order changed!"

    # ---------------- save processed files ----------------
    cols = ["row_id", T, L, "label_id"]
    tr[cols].to_csv(cfg.PROCESSED_FILES["train"], index=False, encoding="utf-8-sig")
    va[cols].to_csv(cfg.PROCESSED_FILES["validation"], index=False, encoding="utf-8-sig")
    te[cols + ["text_in_train"]].to_csv(cfg.PROCESSED_FILES["test"], index=False, encoding="utf-8-sig")
    te.loc[te["text_in_train"], ["row_id"]].to_csv(
        cfg.METRICS_DIR / "test_text_in_train_row_ids.csv", index=False)

    mapping = {"label2id": cfg.LABEL2ID, "id2label": {str(i): l for i, l in cfg.ID2LABEL.items()}}
    save_json(mapping, cfg.LABEL_MAPPING_FILE)

    manifest = pd.concat(manifest_parts, ignore_index=True) if manifest_parts else pd.DataFrame(
        columns=["split", "row_id", "reason", "text_hash"])
    manifest.to_csv(cfg.METRICS_DIR / "split_manifest.csv", index=False)

    # ---------------- summary ----------------
    final = {"train": tr, "validation": va, "test": te}
    dist = pd.DataFrame({n: d[L].value_counts() for n, d in final.items()}).reindex(cfg.LABELS).fillna(0).astype(int)
    pct = (100 * dist / dist.sum()).round(2).add_suffix("_pct")
    table = pd.concat([dist, pct], axis=1)

    summary = {
        "policy": cfg.DATA_POLICY,
        "created": datetime.now().isoformat(timespec="seconds"),
        "pandas_version": pd.__version__,
        "raw_rows": n_raw,
        "processed_rows": {n: len(d) for n, d in final.items()},
        "removed_by_reason": manifest.groupby(["split", "reason"]).size().rename("n").reset_index().to_dict("records"),
        "test_rows_with_text_in_train": int(te["text_in_train"].sum()),
        "test_rows_without_text_in_train": int((~te["text_in_train"]).sum()),
        "class_counts": {n: {k: int(v) for k, v in dist[n].items()} for n in final},
        "raw_file_sha256": {n: file_sha256(cfg.SPLIT_FILES[n]) for n in final},
    }
    save_json(summary, cfg.METRICS_DIR / "data_policy_summary.json")

    print("=" * 70 + f"\nPOLICY {cfg.DATA_POLICY} APPLIED\n" + "=" * 70)
    for n in final:
        print(f"{n:<11} raw={n_raw[n]:>7,}  processed={len(final[n]):>7,}  removed={n_raw[n]-len(final[n]):>5,}")
    print("\nRemoved rows by reason:")
    print(manifest.groupby(["split", "reason"]).size().to_string() if len(manifest) else "  none")
    print(f"\nTest rows whose text appears in train: {int(te['text_in_train'].sum()):,} "
          f"(kept in test; used only for the secondary 'no-overlap' report)")
    print("\nClass distribution after Policy A:")
    print(table.to_string())
    print("\nLabel mapping:")
    for i, l in cfg.ID2LABEL.items():
        print(f"  {i}: {l}")
    print(f"\nSaved to: {cfg.PROCESSED_DIR}\nManifest/summary in: {cfg.METRICS_DIR}")


if __name__ == "__main__":
    main()