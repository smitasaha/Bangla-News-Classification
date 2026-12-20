# configs/config.py
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---------- Raw data (never modified) ----------
DATA_DIR = PROJECT_ROOT / "data" / "labeled"
SPLIT_FILES = {
    "train":      DATA_DIR / "train.csv",
    "validation": DATA_DIR / "validation.csv",
    "test":       DATA_DIR / "test.csv",
}
TEXT_COLUMN = "text"
LABEL_COLUMN = "label"
EXPECTED_NUM_CLASSES = 9
CSV_ENCODING_CANDIDATES = ["utf-8-sig", "utf-8", "utf-16"]

# ---------- Data policy ----------
DATA_POLICY = "A"   # A: dedupe train, dedupe + remove train-overlap from validation, test untouched

# Fixed label order -> label IDs 0..8 (exact strings as they appear in the CSVs)
LABELS = [
    "politics",                                # 0
    "education",                               # 1
    "sports",                                  # 2
    "entertainment, arts, culture and media",  # 3  (your "Culture and Media")
    "crime, law and justice",                  # 4
    "environment",                             # 5
    "business, economics and finances",        # 6
    "science and technology",                  # 7
    "others",                                  # 8
]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}

# ---------- Processed data (written by prepare_splits.py) ----------
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_FILES = {
    "train":      PROCESSED_DIR / "train.csv",
    "validation": PROCESSED_DIR / "validation.csv",
    "test":       PROCESSED_DIR / "test.csv",
}
LABEL_MAPPING_FILE = PROCESSED_DIR / "label_mapping.json"

# ---------- Output folders ----------
RESULTS_DIR     = PROJECT_ROOT / "results"
METRICS_DIR     = RESULTS_DIR / "metrics"
PLOTS_DIR       = RESULTS_DIR / "plots"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
MODELS_DIR      = PROJECT_ROOT / "models"
CACHE_DIR       = PROJECT_ROOT / "cache"

# ---------- Models (one entry each; change a checkpoint here only) ----------
MODELS = {
    "banglabert": {
        "checkpoint": "csebuetnlp/banglabert",
        "output_dir": MODELS_DIR / "banglabert",
        "use_csebuetnlp_normalizer": True,   # used in Step 4
    },
    "mbert": {
        "checkpoint": "bert-base-multilingual-cased",
        "output_dir": MODELS_DIR / "mbert",
        "use_csebuetnlp_normalizer": False,
    },
    "xlm_roberta": {
        "checkpoint": "xlm-roberta-base",
        "output_dir": MODELS_DIR / "xlm_roberta",
        "use_csebuetnlp_normalizer": False,
    },
}

# ---------- Max sequence length ----------
# Decided in Step 3 from TRAIN/VALIDATION token statistics only (never test).
MAX_LENGTH = 512

# ---------- Training hyperparameters (identical for all three models) ----------
SEED = 42
TRAIN = {
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "per_device_train_batch_size": 8,
    "per_device_eval_batch_size": 16,
    "gradient_accumulation_steps": 2,   # effective batch size = 16
    "num_train_epochs": 20,
    "warmup_ratio": 0.1,
    "lr_scheduler_type": "linear",
    "max_grad_norm": 1.0,
    "bf16": True,
    "early_stopping_patience": 2,
    "dataloader_num_workers": 0,        # Windows-safe
    "metric_for_best_model": "macro_f1",
}