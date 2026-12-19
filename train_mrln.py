"""Train MRLN or evaluate an existing checkpoint on an ordered patient cohort."""
import argparse
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from config import (ALIGNMENT_WEIGHT, CANDIDATE_POOL, EPOCHS, LEARNING_RATE,
                    NUM_NEGATIVES, SEED)
from models import MRLN, ContrastiveAlignment
from utils.data_loader import add_data_arguments, load_cohort
from utils.evaluation import evaluate, save_result, test_indices
from utils.losses import focal_loss
from utils.memory_bank import MemoryBank
from utils.metrics import write_rows


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def train(model, cohort, args):
    start, end = cohort.split
    validation = range(end, len(cohort.records))
    bank = MemoryBank(cohort.sizes[3:], args.device)
    align = ContrastiveAlignment()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # All epochs use exactly this patient order. Cache only the input tensors on CPU.
    batches = [cohort.batch(i, "cpu") for i in range(start)]
    history = []
    best = (-float("inf"), -float("inf"))
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        synchronize(args.device)
        t0 = time.perf_counter()
        total = torch.zeros((), device=args.device)
        for codes, labels, ids in batches:
            inputs = [x.to(args.device) for x in codes]
            y, pair = labels.to(args.device), ids.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            logits, icd, ccs = model(inputs, y[:-1])
            signature = bank.signature(inputs)
            negatives, valid = bank.select(icd, signature, pair, args.k)
            loss = ((1 - ALIGNMENT_WEIGHT) * focal_loss(logits, y)
                    + ALIGNMENT_WEIGHT * align(icd, ccs, negatives, valid))
            loss.backward()
            optimizer.step()
            bank.update(ccs, signature, pair)
            total += loss.detach()
        synchronize(args.device)
        t1 = time.perf_counter()
        if not torch.isfinite(total):
            raise RuntimeError("Non-finite training loss")
        peak = torch.cuda.max_memory_allocated() / 2**20 if args.device == "cuda" else None
        scores = evaluate(model, cohort, validation, args.device)
        synchronize(args.device)
        row = dict(epoch=epoch, loss=total.item() / start, train_seconds=t1 - t0,
                   validation_seconds=time.perf_counter() - t1, peak_train_mib=peak, **scores)
        history.append(row)
        write_rows(args.out / "validation.csv", history)
        key = (scores["PRAUC"], scores["Jaccard"])
        if key > best:
            best = key
            state = dict(model=model.state_dict(), cohort=cohort.digest,
                         epoch=epoch, k=args.k, seed=args.seed)
            tmp = args.out / "best.tmp"
            torch.save(state, tmp)
            tmp.replace(args.out / "best.pt")
        print(f"Epoch {epoch}/{args.epochs}  loss={row['loss']:.5f}  "
              f"validation PRAUC={key[0]:.6f}  Jaccard={key[1]:.6f}", flush=True)


def restore(model, path, cohort):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "model" in state:
        if state.get("cohort") != cohort.digest:
            raise ValueError("The checkpoint belongs to a different data export")
        print(f"Selected epoch {state['epoch']}, training K={state['k']}")
        state = state["model"]
    # Do not silently accept incompatible pooling layers or incomplete weights.
    model.load_state_dict(state, strict=True)
    model.eval()


@torch.no_grad()
def frequency(model, cohort, args):
    bank = MemoryBank(cohort.sizes[3:], args.device)
    cached = []
    counts = Counter()
    for i in range(cohort.split[0]):
        codes, _, ids = cohort.batch(i, args.device)
        q, p = model.encoder(*codes)
        signature = bank.signature(codes)
        cached.append((q, p, signature, ids))
        counts["empty_visits"] += int((~signature.any(1)).sum())
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    for _ in range(50):
        for q, p, signature, ids in cached:
            bank.select(q, signature, ids, args.k, counts, generator)
            bank.update(p, signature, ids)
    n = counts["candidates"]
    top = counts["topk"]
    empty = counts["empty_matches"]
    matched = counts["ccs_matches"]

    def pct(a, b):
        return 100.0 * a / b if b else None

    row = dict(dataset=args.dataset, seed=args.seed, passes=50, K=args.k,
               bank_size=bank.size, candidates_per_draw=CANDIDATE_POOL,
               patients=len(cached), visits=sum(len(x[0]) for x in cached),
               empty_visits=counts["empty_visits"], candidates=n, ccs_matches=matched,
               ccs_matches_pct=pct(matched, n), empty_matches=empty,
               empty_share_of_matches_pct=pct(empty, matched),
               matches_excluding_empty_pairs_pct=pct(matched - empty, n - empty),
               same_patient_before=counts["same_patient_before"],
               same_patient_before_pct=pct(counts["same_patient_before"], n),
               topk=top, same_patient_after=counts["same_patient_after"],
               same_patient_after_pct=pct(counts["same_patient_after"], top))
    write_rows(args.out / "frequency.csv", [row])
    print(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--mode", choices=("train", "evaluate", "frequency", "permutation"),
                        default="train")
    parser.add_argument("--full-to-rare", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--k", type=int, default=NUM_NEGATIVES)
    args = parser.parse_args()
    if args.mode == "train" and args.checkpoint:
        parser.error("Use --mode evaluate with an existing checkpoint")
    if args.full_to_rare and (args.mode != "evaluate" or args.dataset.endswith("-rare")):
        parser.error("Use --mode evaluate with a Full cohort for --full-to-rare")
    if args.epochs < 1 or not 1 <= args.k <= CANDIDATE_POOL:
        parser.error("Invalid epoch count or K")
    if args.device == "cpu":
        torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cohort = load_cohort(args)
    model = MRLN(cohort.sizes).to(args.device)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    if args.mode == "train":
        train(model, cohort, args)
    restore(model, args.checkpoint or args.out / "best.pt", cohort)
    if args.mode == "frequency":
        return frequency(model, cohort, args)
    indices = test_indices(cohort, args)
    if args.mode == "permutation":
        runs = [dict(run=i + 1, seed=args.seed + i,
                     **evaluate(model, cohort, indices, args.device, random.Random(args.seed + i)))
                for i in range(5)]
        write_rows(args.out / "permutation.csv", runs)
        summary = []
        for name in ("Jaccard", "PRAUC", "F1", "DDI", "mean_drugs"):
            values = [r[name] for r in runs]
            summary.append(dict(metric=name, mean=np.mean(values), sd=np.std(values, ddof=1)))
        write_rows(args.out / "permutation_summary.csv", summary)
        print(summary)
        return
    scores = evaluate(model, cohort, indices, args.device)
    save_result(cohort, indices, args, "MRLN", scores)


if __name__ == "__main__":
    main()
