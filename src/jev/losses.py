"""Masked categorical cross entropy, teacher KL, and ordinal probability loss."""

import torch

from .batching import KINDS


def model_scores(model, batch):
    return model(batch["input_ids"], batch["attention_mask"], batch["decision_positions"], batch["candidate_slots"])


def masked_distribution(logits, candidate_mask):
    masked = logits.float().masked_fill(~candidate_mask, -torch.inf)
    log_probs = torch.log_softmax(masked, dim=-1).masked_fill(~candidate_mask, 0.0)
    return log_probs, log_probs.exp().masked_fill(~candidate_mask, 0.0)


def loss_terms(logits, batch, mode, rps_weight):
    mask = batch["candidate_mask"]
    log_probs, probs = masked_distribution(logits, mask)
    if mode == "hard":
        targets = torch.zeros_like(probs).scatter_(1, batch["hard_labels"][:, None], 1.0)
        primary = -(targets * log_probs).sum(dim=-1)
    elif mode == "soft":
        targets = batch["teacher_probs"]
        primary = (torch.special.xlogy(targets, targets) - targets * log_probs).sum(dim=-1)
    else:
        raise ValueError(f"unsupported training objective {mode!r}")
    boundaries = mask[:, 1:]
    cumulative_error = (probs - targets).cumsum(dim=-1)[:, :-1]
    rps = (cumulative_error.square() * boundaries).sum(dim=-1) / boundaries.sum(dim=-1)
    rps = rps.masked_fill(batch["kind_ids"] != KINDS.index("score"), 0.0)
    return {"total": primary + rps_weight * rps, "primary": primary, "rps": rps, "probs": probs}
