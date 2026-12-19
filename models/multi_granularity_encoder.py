"""Set encoders for fine and coarse clinical codes, equations 1–6."""
import torch
from torch import nn


class MaskedAttentionPooling(nn.Module):
    """Softmax over valid tokens. A missing code set has a zero summary."""
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1, bias=False)

    def forward(self, tokens, valid):
        logits = self.score(tokens).squeeze(-1)
        logits = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
        weights = logits.softmax(dim=-1).masked_fill(~valid, 0)
        return (weights.unsqueeze(-1) * tokens).sum(dim=1)


class CodeEncoder(nn.Module):
    """Use the same parameters for one modality at both granularities."""
    def __init__(self, dim, heads):
        super().__init__()
        self.input_projection = nn.Sequential(
            nn.Linear(dim, 2 * dim), nn.Tanh(), nn.Linear(2 * dim, dim), nn.Dropout(0.3))
        self.transformer = nn.TransformerEncoderLayer(
            dim, heads, dropout=0.2, batch_first=True)
        self.pool = MaskedAttentionPooling(dim)

    def forward(self, codes, embedding):
        valid = codes.ne(0)
        # Skip the attention computation for entirely empty rows. Even a
        # temporary all-masked softmax can inject NaNs into the backward pass.
        keep = valid.any(dim=1)
        result = embedding.weight.new_zeros(len(codes), embedding.embedding_dim)
        if keep.any():
            tokens = self.input_projection(embedding(codes[keep]))
            contextual = self.transformer(tokens, src_key_padding_mask=~valid[keep])
            result[keep] = self.pool(contextual, valid[keep])
        return result


class MultiGranularityEncoder(nn.Module):
    def __init__(self, sizes, dim, heads):
        super().__init__()
        self.embeddings = nn.ModuleList(
            nn.Embedding(n, dim, padding_idx=0) for n in sizes)
        self.diagnosis = CodeEncoder(dim, heads)
        self.procedure = CodeEncoder(dim, heads)
        self.projection = nn.Sequential(
            nn.Linear(2 * dim, 8 * dim), nn.Tanh(),
            nn.Linear(8 * dim, 8 * dim), nn.Tanh(),
            nn.Linear(8 * dim, 2 * dim), nn.Dropout(0.3))

    def branch(self, diagnoses, procedures, offset):
        d = self.diagnosis(diagnoses, self.embeddings[offset])
        p = self.procedure(procedures, self.embeddings[offset + 1])
        return self.projection(torch.cat((d, p), dim=-1))

    def forward(self, diagnoses, procedures, ccs_diagnoses, ccs_procedures):
        return (self.branch(diagnoses, procedures, 0),
                self.branch(ccs_diagnoses, ccs_procedures, 2))
