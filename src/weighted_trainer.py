# src/weighted_trainer.py
import torch
import torch.nn.functional as F
from transformers import Trainer


class WeightedLossTrainer(Trainer):
    """Trainer using class-weighted cross-entropy.
    Signature matches Transformers 5.22.2:
      compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None)
    Loss = F.cross_entropy(weight=w), i.e. PyTorch's weighted mean
    (sum of w_i * l_i divided by the sum of w_i in the batch).
    """

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        if class_weights is None:
            raise ValueError("class_weights is required")
        self.class_weights = class_weights.detach().clone().float()
        # Our loss is a plain per-micro-batch mean, so force Trainer to divide it
        # by gradient_accumulation_steps.                                   # <-- CHANGED
        self.model_accepts_loss_kwargs = False                              # <-- CHANGED

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]                                   # not mutated
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        outputs = model(**model_inputs)
        logits = outputs.logits
        w = self.class_weights.to(device=logits.device)
        loss = F.cross_entropy(logits.float(), labels, weight=w)   # loss in fp32 even under BF16
        return (loss, outputs) if return_outputs else loss