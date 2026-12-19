"""All visits have equal weight. DDI is aggregated over predicted unordered pairs."""
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from config import THRESHOLD


def metrics(patients, probabilities, ddi):
    p = np.asarray(probabilities)
    visits = [v for patient in patients for v in patient]
    if not visits or p.shape != (len(visits), len(ddi)):
        raise ValueError("One probability per visit and unpadded medication is required")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid medication probabilities")
    y = np.zeros_like(p, dtype=bool)
    for i, visit in enumerate(visits):
        y[i, visit[2]] = True
    pred = p >= THRESHOLD
    overlap = (pred & y).sum(1)
    total = pred.sum(1) + y.sum(1)
    upper = np.triu((ddi != 0) | (ddi.T != 0), k=1)
    counts = pred.astype(np.int64)
    pairs = np.triu(counts.T @ counts, k=1)
    return dict(Jaccard=float(np.mean(overlap / (total - overlap))),
                PRAUC=float(average_precision_score(y, p, average="samples")),
                F1=float(np.mean(2 * overlap / total)),
                DDI=float(pairs[upper].sum() / max(1, pairs.sum())),
                mean_drugs=float(np.mean(pred.sum(1))))


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
