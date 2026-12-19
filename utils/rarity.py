"""Select Full-Test patients without rebuilding records, vocabularies or graphs."""

import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def patient_score(patient, idfs):
    # Repeated occurrences contribute to the mean. Unseen codes are skipped
    # in both the sum and the denominator, without changing the model input.
    sums, count = [], 0
    for field, idf in enumerate(idfs):
        values = [idf[c] for visit in patient for c in visit[field] if c in idf]
        sums.append(sum(values))
        count += len(values)
    return sum(sums) / count if count else 0.0


def fit_train_idf(train):
    """Separate diagnosis/procedure namespaces. One DF contribution per patient."""
    df = Counter(), Counter()
    for patient in train:
        for field, counts in enumerate(df):
            counts.update({code for visit in patient for code in visit[field]})
    idfs = [{c: math.log(len(train) / freq) for c, freq in counts.items()} for counts in df]
    scores = [patient_score(p, idfs) for p in train]
    return df, idfs, scores, float(np.percentile(scores, 75))


def prepare_cohort(records, out: Path, digest):
    from .data_loader import split_points
    train_end, test_end = split_points(len(records))
    df, idfs, train_scores, threshold = fit_train_idf(records[:train_end])
    test_scores = [patient_score(p, idfs) for p in records[train_end:test_end]]
    indices = [train_end + i for i, score in enumerate(test_scores) if score >= threshold]
    visits = sum(len(records[i]) for i in indices)
    print(f"Full={len(records)}  Train={train_end}  Validation={len(records) - test_end}  "
          f"Full-Test={len(test_scores)} -> Rare-Test={len(indices)} ({visits} visits)  "
          f"Train P75={threshold:.12f}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "train_idf.csv", ["type", "code_index", "train_df", "idf"],
              ((kind, c, df[f][c], idfs[f][c])
               for f, kind in enumerate(("diagnosis", "procedure")) for c in sorted(df[f])))
    write_csv(out / "train_scores.csv", ["full_index", "avg_idf"], enumerate(train_scores))
    write_csv(out / "test_scores.csv", ["full_index", "test_index", "avg_idf", "is_rare"],
              ((train_end + i, i, score, int(score >= threshold)) for i, score in enumerate(test_scores)))
    write_csv(out / "rare_test_indices.csv", ["full_index", "test_index", "avg_idf", "visits"],
              ((i, i - train_end, test_scores[i - train_end], len(records[i])) for i in indices))
    summary = {
        "cohort_sha256": digest,
        "index_base": 0, "full_patients": len(records), "train_patients": train_end,
        "validation_patients": len(records) - test_end, "test_patients": len(test_scores),
        "test_start": train_end, "test_stop_exclusive": test_end,
        "rare_test_patients": len(indices), "rare_test_visits": visits,
        "idf": "ln(N_train / patient_df_train)", "unseen_codes": "skip in sum and count",
        "percentile": 75, "interpolation": "linear", "threshold": threshold,
        "rare_if": "avg_idf >= threshold",
    }
    (out / "threshold.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return indices
