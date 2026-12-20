# src/inspect_data.py
"""
Step 1: Inspect the labeled Bangla news CSV files.

Pass 1 (columns not set in config): prints columns + first rows, then exits.
Pass 2 (columns set): full report on missing values, duplicates, class
distribution, text lengths, label consistency and cross-split overlap.

NOTE: The test split is read ONLY for structural / leakage checks.
No modeling decision should be derived from it.
"""
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from configs import config as cfg  # noqa: E402


# ---------------------------------------------------------------- helpers
def read_csv_robust(path: Path):
    """Read a CSV as strings, trying several encodings. Returns (df, encoding)."""
    last_err = None
    for enc in cfg.CSV_ENCODING_CANDIDATES:
        try:
            return pd.read_csv(path, encoding=enc, dtype=str), enc
        except UnicodeDecodeError as err:
            last_err = err
    raise last_err


def normalize_text(s: str) -> str:
    """Unicode NFC + collapse whitespace. Used ONLY for duplicate/overlap detection."""
    s = unicodedata.normalize("NFC", s)
    return re.sub(r"\s+", " ", s).strip()


def text_key(s: str) -> str:
    return hashlib.md5(normalize_text(s).encode("utf-8")).hexdigest()


def length_stats(series: pd.Series) -> dict:
    d = series.describe(percentiles=[0.5, 0.9, 0.95, 0.99])
    return {k: round(float(v), 2) for k, v in d.items()}


def load_splits() -> dict:
    splits = {}
    for name, path in cfg.SPLIT_FILES.items():
        if not Path(path).exists():
            sys.exit(f"[ERROR] File for '{name}' not found: {path}\n"
                     f"        Fix SPLIT_FILES in configs/config.py or move/rename the file.")
        df, enc = read_csv_robust(Path(path))
        print(f"[OK] {name:<10} {path.name:<25} rows={len(df):>7,}  encoding={enc}")
        splits[name] = df
    return splits


def show_columns_and_exit(splits: dict):
    print("\n=== PASS 1: COLUMNS (set TEXT_COLUMN / LABEL_COLUMN in configs/config.py) ===")
    for name, df in splits.items():
        print(f"\n--- {name} --- columns: {list(df.columns)}")
        print(df.head(3).to_string(max_colwidth=70))
    sys.exit("\nSet TEXT_COLUMN and LABEL_COLUMN in configs/config.py, then run again.")


def check_columns(splits: dict):
    for name, df in splits.items():
        for col in (cfg.TEXT_COLUMN, cfg.LABEL_COLUMN):
            if col not in df.columns:
                sys.exit(f"[ERROR] Column '{col}' not found in '{name}'. "
                         f"Available: {list(df.columns)}")


# ---------------------------------------------------------------- analysis
def analyse_split(name: str, df: pd.DataFrame):
    T, L = cfg.TEXT_COLUMN, cfg.LABEL_COLUMN
    text, label = df[T], df[L]

    missing_text = int(text.isna().sum())
    missing_label = int(label.isna().sum())
    norm = text.fillna("").map(normalize_text)
    empty_text = int((norm == "").sum())  # includes NaN

    valid = df[(norm != "") & label.notna()].copy()
    valid[L] = valid[L].str.strip()
    valid["_key"] = valid[T].map(text_key)
    valid["_csv_line"] = valid.index + 2  # +1 header, +1 for 1-based (approximate if CSV has multi-line cells)

    dup_text_rows = int(valid.duplicated("_key").sum())
    dup_full_rows = int(valid.duplicated(["_key", L]).sum())
    label_sets = valid.groupby("_key")[L].agg(lambda x: frozenset(x))
    conflicting = int((label_sets.map(len) > 1).sum())

    counts = valid[L].value_counts()
    n_words = valid[T].map(lambda s: len(normalize_text(s).split()))
    n_chars = valid[T].map(lambda s: len(normalize_text(s)))

    info = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "missing_text": missing_text,
        "missing_label": missing_label,
        "empty_or_whitespace_text": empty_text,
        "valid_rows": int(len(valid)),
        "duplicate_text_rows_beyond_first": dup_text_rows,
        "duplicate_text_and_label_rows": dup_full_rows,
        "texts_with_conflicting_labels": conflicting,
        "num_classes": int(counts.size),
        "class_counts": {str(k): int(v) for k, v in counts.items()},
        "imbalance_ratio_max_over_min": round(float(counts.max() / counts.min()), 2),
        "words_per_article": length_stats(n_words),
        "chars_per_article": length_stats(n_chars),
        "articles_under_10_words": int((n_words < 10).sum()),
    }
    return info, valid, label_sets


def analyse_overlap(valid: dict, label_sets: dict):
    pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
    report, rows = {}, []
    for a, b in pairs:
        ka, kb = set(valid[a]["_key"]), set(valid[b]["_key"])
        inter = ka & kb
        disagree = sum(1 for k in inter if label_sets[a][k] != label_sets[b][k])
        report[f"{a}__{b}"] = {
            "unique_overlapping_texts": len(inter),
            f"rows_in_{b}_affected": int(valid[b]["_key"].isin(inter).sum()),
            f"rows_in_{a}_affected": int(valid[a]["_key"].isin(inter).sum()),
            "overlapping_texts_with_different_labels": int(disagree),
        }
        for split in (a, b):
            sub = valid[split][valid[split]["_key"].isin(inter)]
            for _, r in sub.iterrows():
                rows.append({"pair": f"{a}__{b}", "split": split,
                             "approx_csv_line": int(r["_csv_line"]), "text_hash": r["_key"]})
    return report, pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def main():
    cfg.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_splits()

    if cfg.TEXT_COLUMN is None or cfg.LABEL_COLUMN is None:
        show_columns_and_exit(splits)
    check_columns(splits)

    report, valid, label_sets = {"splits": {}}, {}, {}
    for name, df in splits.items():
        info, v, ls = analyse_split(name, df)
        report["splits"][name] = info
        valid[name], label_sets[name] = v, ls

    # Label-set consistency across splits
    label_universe = {n: sorted(report["splits"][n]["class_counts"].keys()) for n in splits}
    same_labels = len({tuple(v) for v in label_universe.values()}) == 1
    report["label_sets_identical_across_splits"] = same_labels
    report["labels_per_split"] = label_universe

    # Overlap
    overlap_report, overlap_df = analyse_overlap(valid, label_sets)
    report["overlap"] = overlap_report

    # Class distribution table
    all_labels = sorted(set().union(*[set(v) for v in label_universe.values()]))
    table = pd.DataFrame(index=all_labels)
    for n in splits:
        c = pd.Series(report["splits"][n]["class_counts"]).reindex(all_labels).fillna(0).astype(int)
        table[f"{n}_count"] = c
        table[f"{n}_pct"] = (100 * c / c.sum()).round(2)
    table.index.name = "label"

    # ---------------- print ----------------
    print("\n" + "=" * 70 + "\nSPLIT SUMMARY\n" + "=" * 70)
    for n, i in report["splits"].items():
        print(f"\n[{n.upper()}] rows={i['rows']:,}  valid={i['valid_rows']:,}")
        print(f"  missing text={i['missing_text']}  missing label={i['missing_label']}  "
              f"empty/whitespace text={i['empty_or_whitespace_text']}")
        print(f"  duplicate texts (beyond first)={i['duplicate_text_rows_beyond_first']}  "
              f"(same text+label={i['duplicate_text_and_label_rows']})  "
              f"texts with conflicting labels={i['texts_with_conflicting_labels']}")
        print(f"  classes={i['num_classes']}  imbalance ratio (max/min)={i['imbalance_ratio_max_over_min']}")
        w = i["words_per_article"]
        print(f"  words/article: mean={w['mean']} median={w['50%']} p95={w['95%']} max={w['max']}  "
              f"| articles <10 words: {i['articles_under_10_words']}")

    print("\n" + "=" * 70 + "\nCLASS DISTRIBUTION (count and % per split)\n" + "=" * 70)
    print(table.to_string())

    print("\n" + "=" * 70 + "\nCROSS-SPLIT OVERLAP (normalized exact-text match)\n" + "=" * 70)
    for k, v in overlap_report.items():
        print(f"  {k}: {v}")

    print("\n" + "=" * 70 + "\nWARNINGS\n" + "=" * 70)
    warnings = []
    for n, i in report["splits"].items():
        if i["num_classes"] != cfg.EXPECTED_NUM_CLASSES:
            warnings.append(f"{n}: found {i['num_classes']} classes, expected {cfg.EXPECTED_NUM_CLASSES}. "
                            f"Check for typos/casing/spacing in label values: {list(i['class_counts'])}")
        if i["missing_text"] or i["missing_label"] or i["empty_or_whitespace_text"]:
            warnings.append(f"{n}: has missing/empty text or labels.")
        if i["texts_with_conflicting_labels"]:
            warnings.append(f"{n}: identical texts with different labels inside the split.")
    if not same_labels:
        warnings.append("Label sets differ across splits.")
    for k, v in overlap_report.items():
        if v["unique_overlapping_texts"] > 0:
            warnings.append(f"Overlap {k}: {v['unique_overlapping_texts']} shared texts (possible leakage).")
    print("\n".join(f"  [!] {w}" for w in warnings) if warnings else "  None found.")

    # ---------------- save ----------------
    with open(cfg.METRICS_DIR / "data_inspection.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    table.to_csv(cfg.METRICS_DIR / "class_distribution.csv", encoding="utf-8-sig")
    if len(overlap_df):
        overlap_df.to_csv(cfg.METRICS_DIR / "overlap_rows.csv", index=False)
    print(f"\nSaved reports to: {cfg.METRICS_DIR}")


if __name__ == "__main__":
    main()