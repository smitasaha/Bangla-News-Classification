# src/metrics.py
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

NUM_CLASSES = 9
_LABELS = list(range(NUM_CLASSES))


def _logits(eval_pred):
    preds = eval_pred.predictions
    if isinstance(preds, (tuple, list)):
        preds = preds[0]
    return np.asarray(preds), np.asarray(eval_pred.label_ids)


def compute_metrics(eval_pred):
    """Used by Trainer during validation. 'macro_f1' selects the best checkpoint."""
    logits, y = _logits(eval_pred)
    p = logits.argmax(axis=-1)
    mp, mr, mf, _ = precision_recall_fscore_support(
        y, p, labels=_LABELS, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y, p),
            "macro_precision": mp, "macro_recall": mr, "macro_f1": mf,
            "weighted_f1": f1_score(y, p, labels=_LABELS, average="weighted", zero_division=0)}


def full_report(y_true, y_pred, label_names):
    """Used in the final evaluation (Step 6+): per-class report and confusion matrix."""
    rep = classification_report(y_true, y_pred, labels=_LABELS, target_names=label_names,
                                output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=_LABELS)
    return rep, cm