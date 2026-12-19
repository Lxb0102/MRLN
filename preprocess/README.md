# Preparing the Full and Rare cohorts

Run the commands from the repository root. Keep clinical tables and generated records in an authorized local environment. Use only trusted pickle files. The script reads the source tables locally and prints aggregate counts.

## Inputs

Use uncompressed CSVs with their original column names and code strings. Retain leading zeros.

| Directory | Required files |
| --- | --- |
| `raw/mimic-iii/` | `PRESCRIPTIONS.csv`, `DIAGNOSES_ICD.csv`, `PROCEDURES_ICD.csv` |
| `raw/mimic-iv/` | `prescriptions_filtered.csv`, `diagnoses_icd.csv`, `procedures_icd.csv` |
| `raw/maps/` | `ndc2rxnorm_mapping.txt`, `ndc2atc_level4.csv`, `idx2SMILES.pkl`, `drug-atc.csv`, `drug-DDI.csv`, `dx2015.csv`, `pr2015.csv` |
| Additional files in `raw/maps/` for MIMIC-IV | `DXCCSR_v2025-1.csv`, `PRCCSR_v2025-1.csv` |

For MIMIC-IV, the filtered prescription file contains rows from the hospital prescriptions table whose `(subject_id, hadm_id)` occurs in the ICU stays table. When the filtered file is absent, supply `prescriptions.csv` and `icustays.csv` instead. The script filters admission pairs in memory and preserves row order. MIMIC-III also accepts a `prescriptions_filtered.csv` with the original III columns. This file takes priority when present. The reference III counts below use `PRESCRIPTIONS.csv`.

The NDC file is a Python dictionary literal mapping NDC strings to RxNorm concept identifiers. The ATC table supplies `RXCUI` and `ATC5`. The keys of the structure dictionary identify medications with available SMILES. The headerless `drug-atc.csv` contains a compound identifier followed by ATC codes. The TWOSIDES table uses `STITCH 1`, `STITCH 2`, `Polypharmacy Side Effect` and `Side Effect Name`. Use the 2015 single-level CCS files and the 2025.1 CCSR files for diagnoses and procedures.

## Build both cohorts

```bash
python preprocess/prepare.py --dataset mimic-iii --raw raw/mimic-iii --resources raw/maps
python preprocess/prepare.py --dataset mimic-iv --raw raw/mimic-iv --resources raw/maps
```

Each command writes two directories under `datas/`, for example `mimic-iii/` and `mimic-iii-rare/`. Use `--output another-directory` to keep existing outputs intact. Each directory contains a matched set of four files.

The model uses the visit order in the supplied records. To reproduce the order of an existing III Full export, add `--order-reference datas/mimic-iii --output rebuilt` to the raw III command. The script checks vocabularies, patient order and visit contents before applying that order.

| File | Contents |
| --- | --- |
| `records_final.pkl` | Patients in source order, each with visits containing zero-based diagnosis, procedure and medication lists |
| `voc_final.pkl` | Three vocabulary objects with `word2idx` and `idx2word` |
| `diag_proc_ccs.pkl` | Diagnosis and procedure dictionaries with `icd2ccs_idx`, `icd2ccs_word`, `word2idx` and `idx2word` |
| `ddi_A_final.pkl` | Symmetric interaction matrix in the cohort's medication order |

### Cohort rules

1. Discard zero NDCs. The original Full pipeline forward-fills missing prescription fields in source order. The original Rare pipeline discards missing NDCs before forward filling. Both require prescriptions from at least two distinct admissions before mapping and joining.
2. Map NDC through RxNorm to the four-character ATC level 3 prefix. Keep the first ATC entry per RxNorm identifier, require structure availability and retain up to 300 most frequent medication categories. Retain up to 2,000 diagnoses in each database and up to 1,500 procedures in MIMIC-IV. MIMIC-III uses all procedures.
3. Deduplicate codes per admission. Intersect the three modalities on patient and admission identifiers and preserve the original grouping order by subject and admission ID. The intersection can leave a patient with one visit. The script never uses diagnosis or procedure position as a timestamp.
4. For the independent Rare cohort, compute `log(N / df)` over the entire eligible cohort before splitting. A diagnosis and a procedure occupy separate namespaces. Each patient contributes at most once to each code's document frequency. Average all code occurrences across that patient's visits, including repeat occurrences on different visits. Keep the highest-scoring `floor(N/4)` patients, breaking ties by source order, then restore source order and build a separate vocabulary. The training entry point splits patients within each cohort. Full-trained evaluation on a rare subset of the original test set uses a separate train-only IDF protocol.
5. Build DDI edges from the 40 least frequent TWOSIDES side-effect groups, counting compound pairs once and omitting self-interactions. Reindex the matrix to each cohort's vocabulary.

### ICD and clinical categories

The preprocessing script keeps ICD-9 and ICD-10 code strings without conversion. It looks up the 2015 CCS category first. For unmatched MIMIC-IV codes it uses the 2025.1 CCSR inpatient diagnosis category or the procedure `PRCCSR` field. Unmapped codes remain in the ICD branch. The `--iv-rare-ccs-only` option uses the 2015 lookup alone for IV Rare.

The following counts describe the default preprocessing output of this release. Use the same mapping files for training and evaluation.

| Cohort | Patients | Visits | Diagnoses | Procedures | Medications | Mapped diagnosis / procedure categories |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| III Full | 6,350 | 15,032 | 1,958 | 1,430 | 131 | 242 / 205 |
| III Rare | 1,587 | 3,500 | 1,907 | 1,202 | 129 | 241 / 197 |
| IV Full | 8,533 | 19,251 | 1,892 | 1,319 | 130 | 420 / 356 |
| IV Rare | 2,133 | 4,443 | 1,883 | 1,231 | 126 | 419 / 348 |

The mapped category counts differ from Table S1. The IV Rare lookup using 2015 CCS alone yields 215 diagnosis and 173 procedure categories.

## Reuse an existing Full cohort

```bash
python preprocess/prepare.py --dataset mimic-iii --from-full datas/mimic-iii --resources raw/maps
python preprocess/prepare.py --dataset mimic-iv --from-full datas/mimic-iv --resources raw/maps
```

This option generates only the independent Rare cohort. IDF uses all patients in the supplied Full export, so the selected cohort can differ from the raw pipeline after missing-NDC filtering. The script reuses the supplied DDI matrix when available.

To add a missing CCS file to a directory containing matching records and vocabulary files, use the following command. It refuses to replace an existing CCS file.

```bash
python preprocess/prepare.py --dataset mimic-iv --ccs-only datas/mimic-iv --resources raw/maps
```

Both reuse modes recognize the older IV filenames `records_final_4.pkl` and `voc_final_4.pkl` together. In this case only a correspondingly suffixed DDI file is reused, and `--ccs-only` writes `diag_proc_ccs_4.pkl`. Use separate directories with the standard names for training.
