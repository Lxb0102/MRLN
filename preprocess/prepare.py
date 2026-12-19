"""Build the Full and independently trained Rare cohorts used by MRLN."""
import argparse
import ast
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import dill
import numpy as np
import pandas as pd


KEY = ["subject_id", "hadm_id"]
VOCABULARIES = ("diag_voc", "pro_voc", "med_voc")


def load(path):
    with path.open("rb") as stream:
        return dill.load(stream)


def frequent(frame, column, limit):
    counts = frame.groupby(column).size().sort_values(ascending=False)
    return frame[frame[column].isin(counts.head(limit).index)]


def medications(raw, resources, iv, *, rare):
    path = raw / "prescriptions_filtered.csv"
    use_icu = iv and not path.exists()
    if use_icu:
        path = raw / "prescriptions.csv"
    elif not iv and not path.exists():
        path = raw / "PRESCRIPTIONS.csv"
    fields = KEY + ["ndc", "startdate", "starttime", "icustay_id"]
    rx = pd.read_csv(path, usecols=lambda name: name.lower() in fields,
                     dtype={"ndc": "category", "NDC": "category"})
    rx.columns = rx.columns.str.lower()
    if use_icu:
        stays = pd.read_csv(raw / "icustays.csv", usecols=KEY).drop_duplicates()
        rx = rx.loc[pd.MultiIndex.from_frame(rx[KEY]).isin(pd.MultiIndex.from_frame(stays[KEY]))]
    date = "starttime" if iv else "startdate"
    rx = rx.dropna(subset=KEY)
    rx = rx[rx.ndc != "0"]
    if rare:
        rx = rx.dropna(subset=["ndc"])
    rx = rx.ffill().dropna()
    order = KEY.copy()
    if "icustay_id" in rx:
        order.append("icustay_id")
    rx = rx.sort_values(order + [date]).drop(columns="icustay_id", errors="ignore").drop_duplicates()
    counts = rx.groupby("subject_id").hadm_id.nunique()
    rx = rx[rx.subject_id.isin(counts[counts > 1].index)].copy()
    ndc_map = ast.literal_eval((resources / "ndc2rxnorm_mapping.txt").read_text(encoding="utf-8"))
    rx["RXCUI"] = pd.to_numeric(rx.ndc.map(ndc_map), errors="coerce")
    rx = rx.dropna(subset=["RXCUI"]).drop(columns="ndc")
    rx["RXCUI"] = rx.RXCUI.astype("int64")
    atc = pd.read_csv(resources / "ndc2atc_level4.csv", usecols=["RXCUI", "ATC5"])
    atc = atc.drop_duplicates("RXCUI").dropna()
    rx = rx.merge(atc, on="RXCUI", how="inner").drop(columns="RXCUI")
    rx["med"] = rx.pop("ATC5").str.strip().str[:4]
    allowed = load(resources / "idx2SMILES.pkl")
    rx = frequent(rx[rx.med.isin(allowed.keys())].drop_duplicates(), "med", 300)
    return rx[KEY + ["med"]].drop_duplicates()


def clinical_codes(raw, iv, procedure):
    name = "procedures_icd" if procedure else "diagnoses_icd"
    code = "icd_code" if iv else "ICD9_CODE"
    fields = KEY + [code.lower()] + (["seq_num"] if procedure else [])
    frame = pd.read_csv(raw / ((name if iv else name.upper()) + ".csv"),
                        usecols=lambda c: c.lower() in fields, dtype={code: str})
    frame.columns = frame.columns.str.lower()
    key = "proc" if procedure else "diag"
    frame = frame.rename(columns={code.lower(): key}).dropna(subset=KEY + [key])
    frame[key] = frame[key].str.strip()
    frame = frame[frame[key] != ""]
    if procedure:
        frame = frame.sort_values(KEY + ["seq_num"]).drop(columns="seq_num")
    frame = frame.drop_duplicates()
    if procedure and not iv:
        return frame
    return frequent(frame, key, 1500 if procedure else 2000)


def read_cohort(raw, resources, iv, *, rare=False):
    """Use the original subject/admission ordering after intersecting the three tables."""
    meds = medications(raw, resources, iv, rare=rare)
    groups = [meds.groupby(KEY).med.agg(list)]
    for procedure in (False, True):
        key = "proc" if procedure else "diag"
        codes = clinical_codes(raw, iv, procedure)
        codes = codes.merge(meds[KEY].drop_duplicates(), on=KEY, how="inner")
        groups.append(codes.groupby(KEY)[key].agg(list))
    visits = pd.concat(groups, axis=1, join="inner").sort_index()
    if visits.empty:
        raise ValueError("No admissions with all three modalities. Check files and mappings.")
    result = defaultdict(list)
    for (subject, _), diag, proc, med in visits[["diag", "proc", "med"]].itertuples(name=None):
        result[subject].append((diag, proc, med))
    return list(result.values())


def select_rare(patients):
    """Fit IDF before splitting, then keep the highest-scoring quarter in source order."""
    def codes(patient):
        return [(kind, code) for kind in (0, 1) for adm in patient for code in adm[kind]]

    n = len(patients)
    counts = Counter(c for patient in patients for c in set(codes(patient)))
    idf = {c: math.log(n / count) for c, count in counts.items()}

    def score(i):
        items = codes(patients[i])
        return math.fsum(idf[c] for c in items) / len(items)

    indices = sorted(range(n), key=score, reverse=True)[:max(1, n // 4)]
    return [patients[i] for i in sorted(indices)]


def encode(patients):
    voc = {key: SimpleNamespace(word2idx={}, idx2word={}) for key in VOCABULARIES}
    records = []
    for patient in patients:
        visits = []
        for adm in patient:
            visit = []
            for key, codes in zip(VOCABULARIES, adm):
                mapping = voc[key].word2idx
                visit.append([mapping.setdefault(code, len(mapping)) for code in codes])
            visits.append(visit)
        records.append(visits)
    for item in voc.values():
        item.idx2word = {i: word for word, i in item.word2idx.items()}
    return records, voc


def read_existing(directory, iv):
    """Read standard filenames or the older MIMIC-IV suffix in a shared directory."""
    suffix = "_4.pkl" if iv and (directory / "records_final_4.pkl").exists() else ".pkl"
    records = load(directory / ("records_final" + suffix))
    voc = load(directory / ("voc_final" + suffix))
    for j, key in enumerate(VOCABULARIES):
        used = {c for patient in records for adm in patient for c in adm[j]}
        if used != set(voc[key].idx2word):
            raise ValueError(f"Records and {key} have different code domains")
    return records, voc, suffix


def read_full(directory, iv, resources):
    """Recover token strings in the supplied Full order, including every historical visit."""
    records, voc, suffix = read_existing(directory, iv)
    meds = voc["med_voc"].word2idx
    path = directory / ("ddi_A_final" + suffix)
    ddi = load(path) if path.exists() else ddi_matrix(resources, meds)
    if ddi.shape != (len(meds), len(meds)):
        raise ValueError("Full medication vocabulary and DDI shape disagree")
    patients = []
    for patient in records:
        visits = []
        for adm in patient:
            visits.append([[voc[key].idx2word[c] for c in adm[j]]
                           for j, key in enumerate(VOCABULARIES)])
        patients.append(visits)
    return patients, meds, ddi


def crosswalk(path, code, category):
    # Preserve leading zeros. Clean both columns together so blank rows cannot shift labels.
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="latin1")
    frame.columns = frame.columns.str.strip(" '\"")
    codes = frame[code].str.strip(" '\"")
    labels = frame[category].str.strip(" '\"")
    return {k: v for k, v in zip(codes, labels) if k and v}


def load_maps(resources, use_ccsr):
    diag = crosswalk(resources / "dx2015.csv", "ICD-9-CM CODE", "CCS CATEGORY")
    proc = crosswalk(resources / "pr2015.csv", "ICD-9-CM CODE", "CCS CATEGORY")
    if use_ccsr:
        dx10 = crosswalk(resources / "DXCCSR_v2025-1.csv", "ICD-10-CM CODE",
                         "Default CCSR CATEGORY IP")
        pr10 = crosswalk(resources / "PRCCSR_v2025-1.csv", "ICD-10-PCS", "PRCCSR")
        # The project uses bare ICD strings. CCSR fills gaps in the CCS lookup.
        diag = {**dx10, **diag}
        proc = {**pr10, **proc}
    return diag, proc


def map_categories(vocab, mapping):
    words = {c: mapping[c] for c in vocab.word2idx if c in mapping}
    if not words:
        raise ValueError("No ICD codes matched the supplied classification file")
    categories = dict.fromkeys(words.values())
    indices = {v: i for i, v in enumerate(categories)}
    return {
        "word2idx": indices,
        "idx2word": dict(enumerate(categories)),
        "icd2ccs_word": words,
        "icd2ccs_idx": {vocab.word2idx[k]: indices[v] for k, v in words.items()},
    }


def build_ccs(voc, maps):
    return [map_categories(voc[k], m) for k, m in zip(VOCABULARIES, maps)]


def ddi_matrix(resources, meds):
    cid_map = defaultdict(set)
    with (resources / "drug-atc.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream):
            if row:
                codes = [s.strip()[:4] for s in row[1:]]
                cid_map[row[0].strip()].update(meds[s] for s in codes if s in meds)
    pairs = ["STITCH 1", "STITCH 2"]
    effects = ["Polypharmacy Side Effect", "Side Effect Name"]
    table = pd.read_csv(resources / "drug-DDI.csv", usecols=pairs + effects)
    counts = table.groupby(effects).size().sort_values(ascending=False)
    labels = counts.tail(40).index.get_level_values("Side Effect Name")
    interactions = table.loc[table["Side Effect Name"].isin(labels), pairs].drop_duplicates()
    matrix = np.zeros((len(meds), len(meds)), dtype=np.int8)
    for a, b in interactions.itertuples(index=False, name=None):
        for i in cid_map[a]:
            for j in cid_map[b]:
                if i != j:
                    matrix[i, j] = matrix[j, i] = 1
    return matrix


def save(directory, records, voc, maps, ddi):
    ccs = build_ccs(voc, maps)
    artifacts = {"records_final.pkl": records, "voc_final.pkl": voc,
                 "diag_proc_ccs.pkl": ccs, "ddi_A_final.pkl": ddi}
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in artifacts.items():
        with (directory / name).open("wb") as stream:
            dill.dump(data, stream)
    sizes = [len(voc[k].idx2word) for k in VOCABULARIES]
    missing = [n - len(m["icd2ccs_idx"]) for n, m in zip(sizes, ccs)]
    print(directory.name, "patients", len(records), "visits", sum(map(len, records)),
          "diagnoses/procedures/medications", sizes, "CCS", [len(m["idx2word"]) for m in ccs],
          "unmapped diagnoses/procedures", missing)


def match_visit_order(records, vocab, reference):
    """Recover an existing export's ordering only when patients and all codes agree."""
    original, words, _ = read_existing(reference, False)
    if len(original) != len(records) or any(
            words[k].idx2word != vocab[k].idx2word for k in VOCABULARIES):
        raise ValueError("The order reference uses different patients or vocabularies")
    ordered = [[v[:3] for v in patient] for patient in original]
    if any(sorted(a) != sorted(b) for a, b in zip(ordered, records)):
        raise ValueError("Patient order or visit contents differ from the reference")
    return ordered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["mimic-iii", "mimic-iv"])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw", type=Path, help="Directory of MIMIC source CSVs")
    source.add_argument("--from-full", type=Path, help="Build only Rare from existing Full files")
    source.add_argument("--ccs-only", type=Path, help="Add missing CCS mappings to existing files")
    parser.add_argument("--resources", required=True, type=Path, help="Reference files and mappings")
    parser.add_argument("--output", type=Path, default=Path("datas"))
    parser.add_argument("--order-reference", type=Path,
                        help="Retain a verified existing Full export's visit order")
    parser.add_argument("--iv-rare-ccs-only", action="store_true",
                        help="Use only the 2015 CCS lookup in MIMIC-IV-Rare")
    args = parser.parse_args()
    iv = args.dataset == "mimic-iv"
    if args.iv_rare_ccs_only and not iv:
        parser.error("--iv-rare-ccs-only requires --dataset mimic-iv")
    if args.order_reference and not args.raw:
        parser.error("--order-reference is only used for raw data")

    full = args.output / args.dataset
    rare = args.output / (args.dataset + "-rare")
    maps = load_maps(args.resources, iv and (args.raw is not None or not args.iv_rare_ccs_only))
    if args.ccs_only:
        _, voc, suffix = read_existing(args.ccs_only, iv)
        target = args.ccs_only / ("diag_proc_ccs" + suffix)
        ccs = build_ccs(voc, maps)
        with target.open("xb") as stream:
            dill.dump(ccs, stream)
        print(target.name, "CCS categories", [len(m["idx2word"]) for m in ccs])
        return

    if args.from_full:
        if args.from_full.resolve() == rare.resolve():
            parser.error("The input Full and output Rare directories must differ")
        source, meds, ddi = read_full(args.from_full, iv, args.resources)
    else:
        records, voc = encode(read_cohort(args.raw, args.resources, iv))
        if args.order_reference:
            records = match_visit_order(records, voc, args.order_reference)
        meds = voc["med_voc"].word2idx
        ddi = ddi_matrix(args.resources, meds)
        save(full, records, voc, maps, ddi)
        source = read_cohort(args.raw, args.resources, iv, rare=True)

    print("Rare selection pool", len(source))
    records, voc = encode(select_rare(source))
    subset = [meds[code] for code in voc["med_voc"].word2idx]
    if args.raw and args.iv_rare_ccs_only:
        maps = load_maps(args.resources, False)
    save(rare, records, voc, maps, ddi[np.ix_(subset, subset)])


if __name__ == "__main__":
    main()
