"""Offline checks. All patient sequences in this file are synthetic."""
import argparse
import contextlib
import hashlib
import io
import json
import pickle
import random
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import train_mrln
from evaluate_baseline import load_predictions
from models import MRLN, ContrastiveAlignment
from utils.data_loader import load_cohort
from utils.memory_bank import MemoryBank
from utils.metrics import metrics
from utils.rarity import prepare_cohort


def toy(directory):
    def words(n):
        return SimpleNamespace(idx2word=dict(enumerate(map(str, range(n)))),
                               word2idx={str(i): i for i in range(n)})
    vocab = dict(diag_voc=words(4), pro_voc=words(3), med_voc=words(3))
    # First eight patients define the IDF. The next two form Test.
    records = [[[[0, 1], [1, 0], [0, 2]], [[0], [0], [1]]] for _ in range(12)]
    for i in (0, 1, 8):
        records[i] = [[[2], [2], [1]], [[2], [0], [2]]]
    records[9] = [[[3], [1], [0]]]
    ccs = [dict(idx2word={0: "a", 1: "b"}, icd2ccs_idx={0: 0, 1: 1}) for _ in range(2)]
    for name, item in zip(("records_final", "voc_final", "diag_proc_ccs", "ddi_A_final"),
                          (records, vocab, ccs, np.zeros((3, 3)))):
        (directory / (name + ".pkl")).write_bytes(pickle.dumps(item))
    return load_cohort(argparse.Namespace(data_dir=directory, dataset="mimic-iii",
                                          out=directory / "results"))


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1203)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = toy(self.root)

    def test_causal_history_and_set_pooling(self):
        model = MRLN(self.data.sizes).eval()
        codes, target, _ = self.data.batch(3, "cpu")
        with torch.no_grad():
            original = model(codes, target[:-1])[0]
            changed = model(codes, 1 - target[:-1])[0]
            torch.testing.assert_close(original[0], changed[0])
            self.assertFalse(torch.equal(original[1], changed[1]))
            shuffled = [x.flip(1) for x in codes]
            padded = [torch.nn.functional.pad(x, (0, 2)) for x in shuffled]
            torch.testing.assert_close(original, model(padded, target[:-1])[0])
            one = model([x[:1] for x in codes], target[:0])[0]
            torch.testing.assert_close(original[:1], one)
            codes, target, _ = self.data.batch(0, "cpu", random.Random(123))
            self.assertTrue(torch.isfinite(model(codes, target[:-1])[0]).all())

    def test_negative_filter_refill_and_empty_bank(self):
        bank = MemoryBank((3, 3), "cpu", size=4, dim=2)
        codes = [None, None, torch.tensor([[1, 2, 1], [2, 1, 0], [1, 2, 0]]),
                 torch.tensor([[1], [1], [2]])]
        keys = bank.signature(codes)
        self.assertTrue(torch.equal(keys[0], keys[1]))
        pairs = torch.tensor([[1, 0], [2, 0], [1, 1]])
        q = torch.tensor([[1., 0.]])
        n, valid = bank.select(q, keys[:1], pairs[:1])
        self.assertEqual(ContrastiveAlignment()(q, q, n, valid).item(), 0)
        bank.update(torch.tensor([[1., 0.], [0., 1.]]), keys[1:], pairs[1:])
        counts = Counter()
        with patch("torch.randint", return_value=torch.zeros(32, dtype=torch.long)):
            n, valid = bank.select(q, keys[:1], pairs[:1], counts=counts)
        self.assertEqual(counts["ccs_matches"], 32)
        self.assertEqual(counts["same_patient_after"], 4)
        self.assertTrue(valid.all())
        self.assertTrue((n[:, :, 1] == 1).all())

    def test_train_only_selection_and_checked_prediction_order(self):
        c = self.data
        out = self.root / "selection"
        selected = prepare_cohort(c.records, out, c.digest)
        self.assertEqual(selected, [8])
        cutoff = json.loads((out / "threshold.json").read_text())["threshold"]
        table = (out / "train_idf.csv").read_bytes()
        c.records[9][0][0] = [2, 3]
        prepare_cohort(c.records, out, c.digest)
        self.assertEqual(cutoff, json.loads((out / "threshold.json").read_text())["threshold"])
        self.assertEqual(table, (out / "train_idf.csv").read_bytes())
        path = self.root / "export.npz"
        rows = dict(patient_index=np.array([8, 8]), visit_index=np.array([1, 0]),
                    records_sha256=hashlib.sha256((self.root / "records_final.pkl").read_bytes()).hexdigest(),
                    medication_sha256=hashlib.sha256(b'["0","1","2"]').hexdigest(),
                    probabilities=np.array([[0, 0, 1], [0, 1, 0]]))
        np.savez(path, **rows)
        p = load_predictions(path, c, selected)
        self.assertEqual(metrics([c.records[8]], p, c.ddi)["F1"], 1.0)
        rows["visit_index"] = [0, 0]
        np.savez(path, **rows)
        with self.assertRaises(ValueError):
            load_predictions(path, c, selected)

    def test_metrics_count_zero_hits_and_unordered_pairs(self):
        s = metrics([[[[], [], [0]], [[], [], [1]]]],
                    np.array([[0.5, 0.6], [0.8, 0.1]]), np.array([[0, 1], [0, 0]]))
        self.assertAlmostEqual(s["F1"], 1 / 3)
        self.assertEqual(s["DDI"], 1)
        self.assertEqual(s["mean_drugs"], 1.5)

    def test_tiny_end_to_end(self):
        out = self.root / "run"
        opts = ["train_mrln.py", "--data-dir", str(self.root), "--device", "cpu",
                "--out", str(out), "--epochs", "1"]
        for extra in ([], ["--mode", "evaluate", "--full-to-rare"],
                      ["--mode", "frequency"], ["--mode", "permutation"]):
            with patch.object(sys, "argv", opts + extra), contextlib.redirect_stdout(io.StringIO()):
                train_mrln.main()
        for file in ("best.pt", "test/MRLN.csv", "validation.csv", "full-to-rare/MRLN.csv",
                     "frequency.csv", "permutation_summary.csv"):
            self.assertTrue((out / file).is_file(), file)
