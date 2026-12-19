"""Supervised term in equations 13–14. Labels contain no padding column."""
from torch.nn import functional as F
from config import ALPHA, GAMMA


def focal_loss(logits, labels):
    log_pt = -F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    alpha_t = ALPHA * labels + (1 - ALPHA) * (1 - labels)
    return -(alpha_t * (-log_pt.expm1()).pow(GAMMA) * log_pt).sum()
