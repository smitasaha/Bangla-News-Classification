# src/analyze_lengths.py
"""
Step 3: token-length analysis. Uses processed TRAIN and VALIDATION only.
The test file is never opened here.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from configs import config as cfg           # noqa: E402
from utils import save_json                 # noqa: E402

hf_logging.set_verbosity_error()

T, L = cfg.TEXT_COLUMN, cfg.LABEL_COLUMN
CANDIDATE_LENGTHS = [256, 384, 512]
SAMPLE_TRAIN = 20000       # random sample of train (set to None for all rows)
SAMPLE_VAL = 5000          # random sample of validation (set to None for all rows)

try:
    from normalizer import normalize as csebuet_normalize
except ImportError:
    csebuet_normalize = None


def load_split(name, n):
    df = pd.read_csv(cfg.PROCESSED_FILES[name], encoding="utf-8-sig",
                     usecols=[T, L, "label_id"], dtype={T: str, L: str})
    if n is not None and n < len(df):
        df = df.sample(n=n, random_state=cfg.SEED)
    return df.reset_index(drop=True)


def token_lengths(tok, texts, batch=512):
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], add_special_tokens=True,
                  truncation=False, padding=False)
        out.extend(len(ids) for ids in enc["input_ids"])
    return np.array(out)


def summarize(lengths):
    s = {"mean": float(lengths.mean()), "median": float(np.median(lengths)),
         "p90": float(np.percentile(lengths, 90)), "p95": float(np.percentile(lengths, 95)),
         "p99": float(np.percentile(lengths, 99)), "max": int(lengths.max())}
    for m in CANDIDATE_LENGTHS:
        s[f"pct_truncated_{m}"] = float(100 * (lengths > m).mean())
        s[f"token_coverage_{m}"] = float(100 * np.minimum(lengths, m).sum() / lengths.sum())
        s[f"padding_fill_{m}"] = float(100 * np.minimum(lengths, m).mean() / m)
    return s


def main():
    cfg.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    data = {"train": load_split("train", SAMPLE_TRAIN),
            "validation": load_split("validation", SAMPLE_VAL)}
    print({k: len(v) for k, v in data.items()}, "(rows analysed)")

    results, by_class_rows, all_lengths = {}, [], {}
    for key, mcfg in cfg.MODELS.items():
        print(f"\n--- {key}: {mcfg['checkpoint']} ---")
        tok = AutoTokenizer.from_pretrained(mcfg["checkpoint"])
        use_norm = bool(mcfg.get("use_csebuetnlp_normalizer")) and csebuet_normalize is not None
        if mcfg.get("use_csebuetnlp_normalizer") and csebuet_normalize is None:
            print("  [WARN] csebuetnlp normalizer not installed -> using RAW text for this model.")
        print(f"  tokenizer class: {type(tok).__name__} | vocab size: {len(tok)} | normalizer used: {use_norm}")

        results[key] = {"checkpoint": mcfg["checkpoint"], "normalizer_used": use_norm}
        for split, df in data.items():
            texts = df[T].tolist()
            if use_norm:
                texts = [csebuet_normalize(t) for t in texts]
            lens = token_lengths(tok, texts)
            all_lengths[(key, split)] = lens
            results[key][split] = summarize(lens)
            if split == "train":
                tmp = pd.DataFrame({"label": df[L], "len": lens})
                for m in CANDIDATE_LENGTHS:
                    r = tmp.groupby("label")["len"].apply(lambda x: 100 * (x > m).mean())
                    for lab, v in r.items():
                        by_class_rows.append({"model": key, "label": lab,
                                              "max_length": m, "pct_truncated": round(v, 2)})

    save_json(results, cfg.METRICS_DIR / "token_length_stats.json")
    by_class = pd.DataFrame(by_class_rows)
    by_class.to_csv(cfg.METRICS_DIR / "token_length_by_class.csv", index=False)

    # ---------- console report ----------
    rows = []
    for key in results:
        for split in data:
            s = results[key][split]
            rows.append({"model": key, "split": split, "mean": round(s["mean"]),
                         "median": round(s["median"]), "p90": round(s["p90"]),
                         "p95": round(s["p95"]), "p99": round(s["p99"]), "max": s["max"],
                         **{f">{m} %": round(s[f"pct_truncated_{m}"], 1) for m in CANDIDATE_LENGTHS},
                         **{f"cov{m} %": round(s[f"token_coverage_{m}"], 1) for m in CANDIDATE_LENGTHS}})
    print("\n" + "=" * 100 + "\nTOKEN LENGTHS (>N % = share of articles truncated; covN % = share of tokens kept)\n" + "=" * 100)
    print(pd.DataFrame(rows).to_string(index=False))

    print("\nDynamic-padding fill (train sample): average real tokens / cap")
    for key in results:
        print(f"  {key:<12}", {m: f"{results[key]['train'][f'padding_fill_{m}']:.0f}%" for m in CANDIDATE_LENGTHS})

    print("\nPer-class % truncated at each cap (train sample):")
    piv = by_class.pivot_table(index="label", columns=["model", "max_length"], values="pct_truncated")
    print(piv.round(1).to_string())

    # ---------- plots ----------
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4), sharey=True)
    for ax, key in zip(np.atleast_1d(axes), results):
        ax.hist(np.clip(all_lengths[(key, "train")], 0, 1500), bins=60, color="steelblue")
        for m, c in zip(CANDIDATE_LENGTHS, ("green", "orange", "red")):
            ax.axvline(m, color=c, ls="--", label=str(m))
        ax.set_title(key); ax.set_xlabel("tokens (clipped at 1500)"); ax.legend()
    np.atleast_1d(axes)[0].set_ylabel("articles")
    fig.tight_layout(); fig.savefig(cfg.PLOTS_DIR / "token_length_distribution.png", dpi=150); plt.close(fig)

    full = {n: pd.read_csv(cfg.PROCESSED_FILES[n], encoding="utf-8-sig", usecols=[L])[L]
            for n in ("train", "validation")}
    cd = pd.DataFrame({n: s.value_counts() for n, s in full.items()}).reindex(cfg.LABELS)
    ax = cd.iloc[::-1].plot.barh(figsize=(9, 5))
    ax.set_xlabel("articles"); ax.set_title("Class distribution (processed train / validation)")
    plt.tight_layout(); plt.savefig(cfg.PLOTS_DIR / "class_distribution.png", dpi=150); plt.close()

    print(f"\nSaved to {cfg.METRICS_DIR} (token_length_stats.json, token_length_by_class.csv)"
          f"\n      and {cfg.PLOTS_DIR} (token_length_distribution.png, class_distribution.png)")


if __name__ == "__main__":
    main()