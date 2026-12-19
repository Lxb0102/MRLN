"""Evaluate external checkpoints or verified probability exports on the MRLN split."""
import argparse
import hashlib
import importlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from config import ROOT, SEED
from utils.data_loader import add_data_arguments, load_cohort
from utils.evaluation import save_result, score, test_indices

METHODS = ("LEAP", "RETAIN", "GAMENet", "SafeDrug", "COGNet", "MoleRec",
           "CausalMed", "RAREMed", "MR-DTR")


def load_predictions(path, cohort, indices):
    """Align rows by both patient and visit. Reject silent cohort or vocabulary swaps."""
    words = cohort.vocab["med_voc"].idx2word
    ordered = json.dumps([str(words[i]) for i in range(len(words))],
                         ensure_ascii=False, separators=(",", ":")).encode("utf8")
    records = (cohort.directory / "records_final.pkl").read_bytes()
    with np.load(path, allow_pickle=False) as data:
        for key, payload in (("records", records), ("medication", ordered)):
            if data[key + "_sha256"].item() != hashlib.sha256(payload).hexdigest():
                raise ValueError(f"Unmatched {key} digest")
        patients, visits = data["patient_index"], data["visit_index"]
        p = data["probabilities"]
    if (patients.ndim != 1 or patients.shape != visits.shape or
            patients.dtype.kind not in "iu" or visits.dtype.kind not in "iu" or
            p.shape != (len(patients), len(words))):
        raise ValueError("Malformed prediction export")
    rows = {(int(i), int(t)): row for row, (i, t) in enumerate(zip(patients, visits))}
    start, stop = cohort.split
    if len(rows) != len(patients) or any(not (start <= i < stop and 0 <= t < len(cohort.records[i]))
                                        for i, t in rows):
        raise ValueError("Duplicate or out-of-split prediction")
    wanted = [(i, t) for i in indices for t in range(len(cohort.records[i]))]
    if not all(key in rows for key in wanted):
        raise ValueError("Missing selected test visits")
    return p[[rows[key] for key in wanted]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--root", type=Path, help="Local upstream source directory")
    parser.add_argument("--full-to-rare", action="store_true")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    cohort = load_cohort(args)
    indices = test_indices(cohort, args)
    if args.predictions:
        probs = load_predictions(args.predictions, cohort, indices)
    else:
        root = args.root or ROOT / "external" / args.method
        if not root.is_dir() or not args.checkpoint.is_file():
            parser.error("Provide an upstream source directory and matching checkpoint")
        module = importlib.import_module("Baselines.main_" + args.method.replace("-", ""))
        params = {"dataset": args.dataset} if args.method in ("CausalMed", "MoleRec") else {}
        probs = module.predict(root, args.checkpoint, cohort.records, indices,
                               cohort.vocab, cohort.ddi, args.device, **params)
    scores = score(cohort, indices, probs)
    save_result(cohort, indices, args, args.method, scores)


if __name__ == "__main__":
    main()
