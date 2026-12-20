# src/train.py
"""
Fine-tune ONE model.   python src\\train.py --model banglabert
  --smoke  : tiny run (800 train / 256 val samples, 1 epoch). Writes only to cache\\smoke_<model>.
  --resume : continue from the last epoch checkpoint after a crash (same config required).
The TEST set is never loaded here.
"""
import argparse
import math
import platform
import shutil
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import transformers
from torch.utils.data import Subset
from transformers import (AutoModelForSequenceClassification, EarlyStoppingCallback,
                          TrainingArguments)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from configs import config as cfg                                   # noqa: E402
from utils import set_seed, save_json                               # noqa: E402
from data_loader import get_dataset, get_tokenizer, get_collator    # noqa: E402
from class_weights import load_class_weights_tensor                 # noqa: E402
from weighted_trainer import WeightedLossTrainer                    # noqa: E402
from metrics import compute_metrics                                 # noqa: E402
from preprocessing import PREPROCESS_VERSION                        # noqa: E402


def plot_curves(history, path, title):
    tr = [(h["step"], h["loss"]) for h in history if "loss" in h]
    ev = [h for h in history if "eval_loss" in h]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    if tr:
        ax[0].plot(*zip(*tr), label="train loss (logged)", alpha=0.8)
    if ev:
        ax[0].plot([h["step"] for h in ev], [h["eval_loss"] for h in ev], "o-", label="validation loss")
        ax[1].plot([h["epoch"] for h in ev], [h["eval_macro_f1"] for h in ev], "o-", label="val macro-F1")
        ax[1].plot([h["epoch"] for h in ev], [h["eval_accuracy"] for h in ev], "s--", label="val accuracy")
    ax[0].set_xlabel("optimizer step"); ax[0].set_ylabel("weighted CE loss"); ax[0].legend()
    ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(cfg.MODELS))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue from last checkpoint if one exists")
    ap.add_argument("--keep-checkpoints", action="store_true")
    ap.add_argument("--train-batch-size", type=int, default=None, help="OOM fallback, e.g. 4")
    ap.add_argument("--grad-accum", type=int, default=None, help="use with --train-batch-size (keep product = 16)")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("[ERROR] CUDA not available.")
    key, mcfg, hp = args.model, cfg.MODELS[args.model], dict(cfg.TRAIN)
    if args.train_batch_size:
        hp["per_device_train_batch_size"] = args.train_batch_size
    if args.grad_accum:
        hp["gradient_accumulation_steps"] = args.grad_accum
    eff_bs = hp["per_device_train_batch_size"] * hp["gradient_accumulation_steps"]

    set_seed(cfg.SEED)
    tok = get_tokenizer(key)
    train_ds = get_dataset(key, "train", tok=tok)
    val_ds = get_dataset(key, "validation", tok=tok)
    if args.smoke:
        rng = np.random.RandomState(cfg.SEED)
        train_ds = Subset(train_ds, rng.choice(len(train_ds), 800, replace=False).tolist())
        val_ds = Subset(val_ds, rng.choice(len(val_ds), 256, replace=False).tolist())
        hp["num_train_epochs"] = 1

    n_train = len(train_ds)
    steps_per_epoch = math.ceil(math.ceil(n_train / hp["per_device_train_batch_size"])
                                / hp["gradient_accumulation_steps"])
    total_steps = steps_per_epoch * int(hp["num_train_epochs"])
    warmup_steps = int(round(hp["warmup_ratio"] * total_steps))     # warmup_ratio arg missing in 5.22.2

    out_root = (cfg.CACHE_DIR / f"smoke_{key}") if args.smoke else mcfg["output_dir"]
    ckpt_dir, best_dir = out_root / "checkpoints", out_root / "best_model"
    out_root.mkdir(parents=True, exist_ok=True)

    # ---- resume logic: a fresh run never reuses old checkpoints ----
    has_ckpt = ckpt_dir.exists() and any(ckpt_dir.glob("checkpoint-*"))
    resume = bool(args.resume and has_ckpt and not args.smoke)
    if not resume and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    if args.resume and not resume and not args.smoke:
        print("[resume] no checkpoint found -> starting from scratch")

    print(f"model={key} ({mcfg['checkpoint']}) | MAX_LENGTH={cfg.MAX_LENGTH} | preprocessing={PREPROCESS_VERSION}")
    print(f"train={n_train:,} val={len(val_ds):,} | micro-batch={hp['per_device_train_batch_size']} "
          f"x accum={hp['gradient_accumulation_steps']} = effective {eff_bs}")
    print(f"~{steps_per_epoch:,} optimizer steps/epoch | total ~{total_steps:,} | "
          f"warmup_steps={warmup_steps} | epochs(cap)={int(hp['num_train_epochs'])} | RESUME={resume}")

    weights = load_class_weights_tensor()
    model = AutoModelForSequenceClassification.from_pretrained(
        mcfg["checkpoint"], num_labels=len(cfg.LABELS), id2label=cfg.ID2LABEL, label2id=cfg.LABEL2ID)

    targs = TrainingArguments(
        output_dir=str(ckpt_dir),
        eval_strategy="epoch", save_strategy="epoch",
        learning_rate=hp["learning_rate"], weight_decay=hp["weight_decay"],
        per_device_train_batch_size=hp["per_device_train_batch_size"],
        per_device_eval_batch_size=hp["per_device_eval_batch_size"],
        gradient_accumulation_steps=hp["gradient_accumulation_steps"],
        num_train_epochs=hp["num_train_epochs"],
        warmup_steps=warmup_steps, lr_scheduler_type=hp["lr_scheduler_type"],
        max_grad_norm=hp["max_grad_norm"], bf16=hp["bf16"],
        dataloader_num_workers=hp["dataloader_num_workers"],
        load_best_model_at_end=True, metric_for_best_model=hp["metric_for_best_model"],
        greater_is_better=True, save_total_limit=2,
        logging_steps=100, report_to="none", seed=cfg.SEED, data_seed=cfg.SEED,
        remove_unused_columns=False,
    )
    trainer = WeightedLossTrainer(
        model=model, args=targs, data_collator=get_collator(tok),
        train_dataset=train_ds, eval_dataset=val_ds, processing_class=tok,
        compute_metrics=compute_metrics, class_weights=weights,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=hp["early_stopping_patience"])],
    )

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=True if resume else None)
    train_seconds = time.time() - t0
    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    print(f"\nTraining finished in {train_seconds / 60:.1f} min (this session) | peak GPU memory {peak_gib:.2f} GiB")

    if args.smoke:
        sec_per_step = result.metrics["train_runtime"] / max(1, trainer.state.global_step)
        full_steps_per_epoch = math.ceil(math.ceil(64250 / hp["per_device_train_batch_size"])
                                         / hp["gradient_accumulation_steps"])
        est_h = sec_per_step * full_steps_per_epoch * cfg.TRAIN["num_train_epochs"] / 3600
        print(f"smoke: {sec_per_step:.2f} s/optimizer step (includes warm-up overhead)")
        print(f"rough worst-case training time for {int(cfg.TRAIN['num_train_epochs'])} epochs: ~{est_h:.1f} h "
              f"(early stopping will usually end sooner; validation time not included)")
        print("val metrics:", {k: round(v, 4) for k, v in trainer.evaluate().items() if isinstance(v, float)})
        print(f"\nSMOKE TEST OK. Safe to delete: {out_root}")
        return

    # ---------- save artifacts (best model is loaded in memory) ----------
    best_ckpt = trainer.state.best_model_checkpoint
    trainer.save_model(str(best_dir))
    tok.save_pretrained(str(best_dir))
    save_json({"label2id": cfg.LABEL2ID, "id2label": {str(k): v for k, v in cfg.ID2LABEL.items()}},
              best_dir / "label_mapping.json")
    shutil.copy(cfg.METRICS_DIR / "class_weights.json", best_dir / "class_weights.json")

    val = trainer.evaluate(eval_dataset=val_ds, metric_key_prefix="val")
    save_json({k: (float(v) if isinstance(v, (int, float)) else v) for k, v in val.items()},
              cfg.METRICS_DIR / f"{key}_validation_metrics.json")
    save_json(trainer.state.log_history, cfg.METRICS_DIR / f"{key}_training_history.json")
    plot_curves(trainer.state.log_history, cfg.PLOTS_DIR / f"{key}_training_curves.png", key)

    # written LAST: its existence means "training fully finished"
    save_json({
        "model_key": key, "checkpoint": mcfg["checkpoint"], "max_length": cfg.MAX_LENGTH,
        "preprocessing_version": PREPROCESS_VERSION, "data_policy": cfg.DATA_POLICY,
        "normalizer_used": bool(mcfg.get("use_csebuetnlp_normalizer")),
        "hyperparameters": hp, "warmup_steps_computed": warmup_steps,
        "optimizer": targs.optim, "seed": cfg.SEED,
        "n_train": n_train, "n_validation": len(val_ds),
        "best_checkpoint_dir": str(best_ckpt), "best_validation_macro_f1": float(trainer.state.best_metric),
        "epochs_completed": float(trainer.state.epoch), "global_steps": int(trainer.state.global_step),
        "resumed": resume, "train_seconds_last_session": train_seconds,
        "train_seconds": train_seconds, "peak_gpu_gib": peak_gib,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "python": platform.python_version()},
    }, best_dir / "training_config.json")

    if not args.keep_checkpoints:
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    print(f"\nBest val macro-F1: {trainer.state.best_metric:.4f} | model saved to {best_dir}")


if __name__ == "__main__":
    main()