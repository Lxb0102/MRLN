"""Visit-level ICD–CCS alignment, equation 7."""
import torch
from torch import nn
from torch.nn import functional as F

from config import TEMPERATURE


class ContrastiveAlignment(nn.Module):
    def __init__(self, temperature=TEMPERATURE):
        super().__init__()
        self.temperature = temperature

    def forward(self, query, positive, negatives, valid):
        # The positive remains differentiable. Memory-bank entries are detached.
        q = F.normalize(query, dim=1)
        pos = (q * F.normalize(positive, dim=1)).sum(dim=1, keepdim=True)
        neg = torch.bmm(negatives, q.unsqueeze(-1)).squeeze(-1)
        logits = torch.cat((pos, neg.masked_fill(~valid, -torch.inf)), dim=1)
        targets = torch.zeros(len(q), dtype=torch.long, device=q.device)
        # A row with a positive alone contributes zero.
        return F.cross_entropy(logits / self.temperature, targets, reduction="sum")
