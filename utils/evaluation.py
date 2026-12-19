"""Shared Test indices and scoring for MRLN and external baseline checkpoints."""
import hashlib
from collections import Counter

import torch

from config import THRESHOLD
from .metrics import metrics, write_rows
from .rarity import prepare_cohort


def test_indices(cohort, args):
    start, stop = cohort.split
    if not args.full_to_rare:
        return list(range(start, stop))
    if args.dataset.endswith("-rare"):
        raise ValueError("Full-to-Rare requires a Full dataset and a Full checkpoint")
    indices = prepare_cohort(cohort.records, args.out / "selection", cohort.digest)
    if not indices:
        raise ValueError("No Full-Test patients reached the training cutoff")
    return indices


def score(cohort, indices, probabilities):
    return metrics([cohort.records[i] for i in indices], probabilities, cohort.ddi)


def save_result(cohort, indices, args, method, scores):
    scenario = "full-to-rare" if args.full_to_rare else "test"
    fingerprint = hashlib.sha256(",".join(map(str, indices)).encode()).hexdigest()
    row = dict(dataset=args.dataset, method=method, setting=scenario,
               patients=len(indices), visits=sum(len(cohort.records[i]) for i in indices),
               threshold=THRESHOLD, **scores, cohort_sha256=cohort.digest,
               indices_sha256=fingerprint)
    write_rows(args.out / scenario / (method + ".csv"), [row])
    print(row)
    return row


@torch.no_grad()
def evaluate(model, cohort, indices, device, shuffle=None):
    model.eval()
    counts = Counter()
    probabilities = []
    for i in indices:
        codes, target, _ = cohort.batch(i, device, shuffle)
        logits, _, _ = model(codes, target[:-1], counts)
        probabilities.append(logits.sigmoid().cpu())
    scores = score(cohort, indices, torch.cat(probabilities).numpy())
    n = counts["valid"]
    scores.update(valid_gates=n, negative_gates=counts["negative"],
                  negative_gate_pct=100 * counts["negative"] / n if n else None)
    return scores
