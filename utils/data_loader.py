"""One ordered patient per batch, with separate code namespaces and vocabulary checks."""
import hashlib
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from config import DATA, OUTPUT

VOC_KEYS = ("diag_voc", "pro_voc", "med_voc")


def load_pickle(path):
    # Only open trusted local data. The release vocabularies contain no custom classes.
    with path.open("rb") as stream:
        return pickle.load(stream)


def split_points(n):
    # The original patient slices are Train, Test and then Validation.
    start = n * 2 // 3
    end = start + (n - start) // 2
    if end <= start:
        raise ValueError("The cohort is too small to split")
    return start, end


def add_data_arguments(parser):
    from config import DATASETS
    parser.add_argument("--dataset", choices=DATASETS, default="mimic-iii")
    parser.add_argument("--data-dir", type=Path, help="Directory of one processed cohort")
    parser.add_argument("--out", type=Path, help="Run directory, default outputs/<dataset>")
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class Cohort:
    records: list
    vocab: dict
    ccs: list
    ddi: np.ndarray
    sizes: tuple
    digest: str
    directory: Path

    @property
    def split(self):
        return split_points(len(self.records))

    def batch(self, index, device, shuffle=None):
        patient = self.records[index]
        def pad(rows):
            vectors = []
            for row in rows:
                codes = list(dict.fromkeys(row))
                if shuffle is not None:
                    shuffle.shuffle(codes)
                vectors.append(torch.tensor([i + 1 for i in codes] or [0], dtype=torch.long))
            return pad_sequence(vectors, batch_first=True).to(device)

        codes = [pad(v[k] for v in patient) for k in (0, 1)]
        for k, mapping in enumerate(self.ccs):
            lookup = mapping["icd2ccs_idx"]
            codes.append(pad([lookup[c] for c in v[k] if c in lookup] for v in patient))
        labels = torch.zeros(len(patient), self.sizes[2])
        for t, visit in enumerate(patient):
            labels[t, visit[2]] = 1
        # The pair is unique within the data file, even without source admission IDs.
        visits = torch.arange(len(patient), device=device)
        ids = torch.stack((torch.full_like(visits, index), visits), dim=1)
        return codes, labels.to(device), ids


def load_cohort(args):
    directory = args.data_dir or DATA / args.dataset
    if not directory.is_dir():
        raise FileNotFoundError(f"Prepare {args.dataset} first or provide --data-dir")
    files = [directory / (name + ".pkl") for name in
             ("records_final", "voc_final", "diag_proc_ccs", "ddi_A_final")]
    records, voc, ccs, ddi = map(load_pickle, files)
    records = [[v[:3] for v in p] for p in records]
    ddi = np.asarray(ddi)
    sizes = tuple(len(voc[k].idx2word) for k in VOC_KEYS)
    if len(ccs) != 2 or ddi.shape != (sizes[2], sizes[2]):
        raise ValueError("Invalid CCS or DDI dimensions for this vocabulary")
    for k, key in enumerate(VOC_KEYS):
        v = voc[key]
        if any(v.word2idx[v.idx2word[i]] != i for i in range(sizes[k])):
            raise ValueError("Non-invertible vocabulary")
    for k, m in enumerate(ccs):
        if any(not (0 <= i < sizes[k] and 0 <= c < len(m["idx2word"]))
               for i, c in m["icd2ccs_idx"].items()):
            raise ValueError("Incompatible CCS mapping")
    for patient in records:
        if not patient or any(len(v) != 3 or any(
                not row or min(row) < 0 or max(row) >= sizes[k]
                for k, row in enumerate(v)) for v in patient):
            raise ValueError("Invalid visit or record index outside the supplied vocabularies")
    # Embedding tables reserve index zero. Drug indicators have no padding column.
    sizes = (sizes[0] + 1, sizes[1] + 1, sizes[2],
             len(ccs[0]["idx2word"]) + 1, len(ccs[1]["idx2word"]) + 1)
    digest = hashlib.sha256(b"".join(hashlib.sha256(f.read_bytes()).digest() for f in files)).hexdigest()
    start, end = split_points(len(records))
    if args.out is None:
        args.out = OUTPUT / args.dataset / digest[:12]
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{args.dataset}  patients={len(records)}  visits={sum(map(len, records))}  "
          f"train={start}  validation={len(records)-end}  test={end-start}  cohort={digest[:12]}")
    return Cohort(records, voc, ccs, ddi, sizes, digest, directory)
