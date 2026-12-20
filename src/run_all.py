# src/run_all.py
"""
Run train -> validation eval -> test eval for each model, one after another.
  python src\\run_all.py                 (all three models; auto-resumes interrupted training)
  python src\\run_all.py --force         (redo everything from scratch)
  python src\\run_all.py --models mbert  (only some models)
A step is skipped only if its results match the CURRENT config (MAX_LENGTH, epochs).
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from configs import config as cfg          # noqa: E402
from utils import load_json                # noqa: E402

PY = sys.executable
LOG_DIR = PROJECT_ROOT / "logs"
ENV = {**os.environ, "PYTHONUTF8": "1", "HF_HUB_DISABLE_SYMLINKS_WARNING": "1"}


def tcfg_path(key):
    return cfg.MODELS[key]["output_dir"] / "best_model" / "training_config.json"


def trained_ok(key):
    """Training finished AND was done with the current MAX_LENGTH / epoch cap."""
    f = tcfg_path(key)
    if not f.exists():
        return False
    try:
        c = load_json(f)
        return (c.get("max_length") == cfg.MAX_LENGTH and
                c["hyperparameters"]["num_train_epochs"] == cfg.TRAIN["num_train_epochs"])
    except Exception:
        return False


def eval_done(key, split):
    """evaluate.py output exists, has 'overall', and is newer than the trained model."""
    f = cfg.METRICS_DIR / f"{key}_{split}_metrics.json"
    if not f.exists() or not tcfg_path(key).exists():
        return False
    try:
        return "overall" in load_json(f) and f.stat().st_mtime >= tcfg_path(key).stat().st_mtime
    except Exception:
        return False


def has_checkpoint(key):
    d = cfg.MODELS[key]["output_dir"] / "checkpoints"
    return d.exists() and any(d.glob("checkpoint-*"))


def run(cmd, log_name, append=False):
    LOG_DIR.mkdir(exist_ok=True)
    log_path = LOG_DIR / log_name
    print(f"\n>>> {' '.join(cmd)}\n    log: {log_path}", flush=True)
    t0 = time.time()
    with open(log_path, "a" if append else "w", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=ENV, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            sys.stdout.write(line); log.write(line)
        p.wait()
    ok = p.returncode == 0
    print(f"<<< {'OK' if ok else 'FAILED (exit ' + str(p.returncode) + ')'} in {(time.time() - t0) / 60:.1f} min", flush=True)
    return ok


def comparison(models):
    rows = []
    for key in models:
        if not (trained_ok(key) and eval_done(key, "validation") and eval_done(key, "test")):
            print(f"[comparison] {key}: results incomplete or from a different config, skipped")
            continue
        v = load_json(cfg.METRICS_DIR / f"{key}_validation_metrics.json")["overall"]
        t = load_json(cfg.METRICS_DIR / f"{key}_test_metrics.json")["overall"]
        c = load_json(tcfg_path(key))
        best_train_val = c.get("best_validation_macro_f1")
        rows.append({
            "model": key, "max_length": c["max_length"], "epochs_run": c["epochs_completed"],
            "val_macro_f1_recomputed": v["macro_f1"], "val_macro_f1_during_training": best_train_val,
            "val_diff": abs(v["macro_f1"] - best_train_val) if best_train_val is not None else None,
            "test_accuracy": t["accuracy"], "test_macro_precision": t["macro_precision"],
            "test_macro_recall": t["macro_recall"], "test_macro_f1": t["macro_f1"],
            "test_weighted_f1": t["weighted_f1"],
            "train_minutes_last_session": round(c.get("train_seconds", 0) / 60, 1)})
    if rows:
        df = pd.DataFrame(rows).round(4)
        df.to_csv(cfg.METRICS_DIR / "model_comparison_test.csv", index=False)
        print("\n" + "=" * 110 + "\nMODEL COMPARISON (primary metric: test_macro_f1)\n" + "=" * 110)
        print(df.to_string(index=False))
        bad = df[df["val_diff"] > 0.01]
        if len(bad):
            print("\n[!] CONSISTENCY WARNING: recomputed validation macro-F1 differs from the training-time "
                  "value by more than 0.01 for:", list(bad["model"]),
                  "\n    Do NOT trust these results; send me this table and the training log.")
        else:
            print("\nConsistency check passed: recomputed validation macro-F1 matches training-time value (<0.01).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["banglabert", "mbert", "xlm_roberta"],
                    choices=list(cfg.MODELS))
    ap.add_argument("--smoke-first", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--train-batch-size", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    args = ap.parse_args()

    extra = []
    if args.train_batch_size:
        extra += ["--train-batch-size", str(args.train_batch_size)]
    if args.grad_accum:
        extra += ["--grad-accum", str(args.grad_accum)]

    print(f"CONFIG: MAX_LENGTH={cfg.MAX_LENGTH} | epochs(cap)={cfg.TRAIN['num_train_epochs']}")
    t_start, failures = time.time(), []

    if args.smoke_first:
        for key in args.models:
            if not run([PY, "src/train.py", "--model", key, "--smoke", *extra], f"{key}_smoke.log"):
                sys.exit(f"[STOP] Smoke test failed for {key}. See logs\\{key}_smoke.log.")

    for key in args.models:
        print("\n" + "#" * 90 + f"\n# MODEL: {key}\n" + "#" * 90)
        if args.force or not trained_ok(key):
            resume = (not args.force) and has_checkpoint(key)
            cmd = [PY, "src/train.py", "--model", key, *extra] + (["--resume"] if resume else [])
            if resume:
                print(f"[resume] checkpoint found for {key}; continuing")
            if not run(cmd, f"{key}_train.log", append=resume):
                failures.append(f"{key}: training"); continue
        else:
            print(f"[skip] {key} already trained with the current config")

        for split in ("validation", "test"):
            if args.force or not eval_done(key, split):
                if not run([PY, "src/evaluate.py", "--model", key, "--split", split], f"{key}_eval_{split}.log"):
                    failures.append(f"{key}: eval {split}"); break
            else:
                print(f"[skip] {key} {split} already evaluated")

    comparison(args.models)
    print(f"\nTotal time: {(time.time() - t_start) / 3600:.2f} h")
    if failures:
        print("FAILURES:", *failures, sep="\n  ")
        sys.exit(1)
    print("ALL DONE")


if __name__ == "__main__":
    main()