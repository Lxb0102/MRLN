"""Multi-granularity representation learning for medication recommendation."""
from torch import nn

from config import EMB_DIM, NHEAD
from .multi_granularity_encoder import MultiGranularityEncoder
from .drug_decoder import DrugDecoder


class MRLN(nn.Module):
    def __init__(self, sizes, dim=EMB_DIM, heads=NHEAD):
        super().__init__()
        d, p, m, cd, cp = sizes
        self.encoder = MultiGranularityEncoder((d, p, cd, cp), dim, heads)
        self.decoder = DrugDecoder(2 * dim, m)

    def forward(self, codes, history, gate_counts=None):
        icd, ccs = self.encoder(*codes)
        logits = self.decoder(icd, ccs, history, gate_counts)
        return logits, icd, ccs
