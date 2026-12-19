"""Shared medication matching and strictly historical reuse, equations 8–12."""
import torch
from torch import nn


class DrugDecoder(nn.Module):
    def __init__(self, dim, num_drugs):
        super().__init__()
        self.medications = nn.Parameter(torch.randn(dim, num_drugs))
        self.gate = nn.Sequential(nn.Linear(2 * dim, 4 * dim), nn.Tanh(),
                                  nn.Linear(4 * dim, num_drugs), nn.Tanh(),
                                  nn.Dropout(0.2))

    def branch(self, visits, history, counts):
        n = len(visits)
        scores = visits @ self.medications
        # Pair only h < t. Last-visit labels never enter this module.
        t, h = torch.tril_indices(n, n, offset=-1, device=visits.device)
        if len(h) == 0:
            return scores
        gates = self.gate(torch.cat((visits[t], visits[h]), dim=-1))
        drugs = history[h]
        if counts is not None:
            valid = drugs.bool()
            counts["valid"] += int(valid.sum())
            counts["negative"] += int(((gates < 0) & valid).sum())
        return scores.index_add(0, t, gates * drugs)

    def forward(self, icd, ccs, history, counts=None):
        if len(history) != len(icd) - 1:
            raise ValueError("Expected medication history through the penultimate visit")
        return self.branch(icd, history, counts) + self.branch(ccs, history, counts)
