"""FIFO of detached CCS embeddings, exact set signatures and local visit IDs."""
import torch
from torch.nn import functional as F

from config import MEMORY_BANK_SIZE, CANDIDATE_POOL, EMB_DIM, NUM_NEGATIVES


class MemoryBank:
    def __init__(self, ccs_sizes, device, size=MEMORY_BANK_SIZE, dim=2 * EMB_DIM):
        self.size = size
        self.ptr = 0
        self.widths = ccs_sizes
        self.vectors = torch.zeros(size, dim, device=device)
        self.signatures = torch.zeros(size, sum(ccs_sizes) - 2, dtype=torch.bool, device=device)
        self.ids = torch.full((size, 2), -1, dtype=torch.long, device=device)
        self.valid = torch.zeros(size, dtype=torch.bool, device=device)

    def signature(self, codes):
        parts = []
        for tokens, width in zip(codes[2:], self.widths):
            bits = torch.zeros(len(tokens), width, dtype=torch.bool, device=tokens.device)
            bits.scatter_(1, tokens, True)
            parts.append(bits[:, 1:])  # remove padding, keep the two namespaces distinct
        return torch.cat(parts, dim=1)

    @torch.no_grad()
    def update(self, reps, signatures, ids):
        n = len(reps)
        first = max(n - self.size, 0)
        slots = (self.ptr + torch.arange(first, n, device=reps.device)) % self.size
        values = reps[first:]
        self.vectors[slots] = F.normalize(values, dim=1)
        self.signatures[slots] = signatures[first:]
        self.ids[slots] = ids[first:]
        self.valid[slots] = (torch.isfinite(values).all(1) & values.ne(0).any(1)
                             & ids[first:].ge(0).all(1))
        self.ptr = (self.ptr + n) % self.size

    @torch.no_grad()
    def select(self, query, signatures, ids, k=NUM_NEGATIVES, counts=None, generator=None):
        if not 1 <= k <= CANDIDATE_POOL:
            raise ValueError("K must fit in the candidate pool")
        slots = self.valid.nonzero(as_tuple=True)[0]
        if not len(slots):
            return self.vectors.new_empty(len(query), 0, self.vectors.size(1)), signatures[:, :0]

        def draw(pool):
            return pool[torch.randint(len(pool), (CANDIDATE_POOL,), device=query.device,
                                      generator=generator)]

        # One shared draw per patient. A match requires both sets to be identical.
        candidates = draw(slots)
        same = (signatures[:, None] == self.signatures[candidates]).all(-1)
        q = F.normalize(query, dim=1)
        sim = (q @ self.vectors[candidates].T).masked_fill(same, -torch.inf)
        top = sim.topk(k, dim=1).indices
        chosen = candidates[top]
        valid = ~same.gather(1, top)
        for i in (~valid.all(1)).nonzero(as_tuple=True)[0].tolist():
            eligible = slots[(self.signatures[slots] != signatures[i]).any(-1)]
            if not len(eligible):
                continue
            missing = ~valid[i]
            extra = draw(eligible)
            scores = self.vectors[extra] @ q[i]
            chosen[i, missing] = extra[scores.topk(int(missing.sum())).indices]
            valid[i] = True

        if counts is not None:
            def other_visit(pairs):
                return (ids[:, :1] == pairs[..., 0]) & (ids[:, 1:] != pairs[..., 1])
            counts["candidates"] += same.numel()
            counts["ccs_matches"] += int(same.sum())
            counts["empty_matches"] += int((same & ~signatures.any(1, keepdim=True)).sum())
            counts["same_patient_before"] += int(other_visit(self.ids[candidates]).sum())
            counts["topk"] += int(valid.sum())
            counts["same_patient_after"] += int((other_visit(self.ids[chosen]) & valid).sum())
        return self.vectors[chosen].masked_fill(~valid.unsqueeze(-1), 0), valid
