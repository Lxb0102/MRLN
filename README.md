# MRLN

This repository contains the code for our paper **From Sparse Evidence to Shared Semantics: Robust Medication Recommendation via Multi-Granularity Representation Learning**.

> **Synthetic samples only.** The [sample data](datas/README.md) illustrate the input format and let you run the code. This package contains no MIMIC patient records. The statistics in Table S1 refer to the study cohorts.

## Model Overview

At visit *t*, MRLN recommends medications using the patient's current diagnoses and procedures together with previous visits. The model consists of three main components.

1. **Multi-granularity Input Representation** encodes diagnosis and procedure codes at the ICD and clinical-category levels to obtain two visit representations, *N*<sub>d</sub><sup>t</sup> and *N*<sub>s</sub><sup>t</sup>.
2. **Contrastive Alignment** brings the ICD and clinical-category representations of the same visit closer together.
3. **Drug Representation** combines medication scores for the current visit with previously prescribed medications. Matching Enhancement (ME) determines how much each historical prescription contributes to the final prediction *M̂*<sup>t</sup>.

## Prerequisites

Use Python 3.11 and PyTorch 2.2 or later. Install the dependencies listed in [requirements.txt](requirements.txt) from the project root.

```bash
python -m pip install -r requirements.txt
```

## Data Source

| Dataset | Source |
| --- | --- |
| MIMIC-III | [MIMIC-III Clinical Database v1.4](https://physionet.org/content/mimiciii/1.4/) |
| MIMIC-IV | [MIMIC-IV v2.2](https://physionet.org/content/mimiciv/2.2/) |

Both datasets require authorized access through PhysioNet. Keep patient-level records and derived data in the authorized environment.

We use [Clinical Classifications Software (CCS)](https://hcup-us.ahrq.gov/toolssoftware/ccs/ccs.jsp) to group ICD-9-CM codes. For MIMIC-IV, the preprocessing script retains both ICD-9 and ICD-10 codes and uses [Clinical Classifications Software Refined (CCSR)](https://hcup-us.ahrq.gov/toolssoftware/ccsr/ccs_refined.jsp) to supplement unmatched ICD-10 codes.

### Statistics of the Datasets

Table S1 of the paper reports the following statistics for the Full and Rare datasets.

| Items | MIMIC-III | MIMIC-III-Rare | MIMIC-IV | MIMIC-IV-Rare |
| --- | ---: | ---: | ---: | ---: |
| Patients | 6,350 | 1,587 | 8,533 | 2,133 |
| Clinical events | 15,032 | 3,500 | 19,251 | 4,443 |
| ICD Diagnoses | 1,958 | 1,907 | 1,892 | 1,883 |
| CCS Diagnoses | 241 | 241 | 438 | 215 |
| ICD Procedures | 1,430 | 1,202 | 1,319 | 1,231 |
| CCS Procedures | 202 | 193 | 387 | 173 |
| Medicines | 131 | 129 | 130 | 126 |
| Avg / Max visits | 2.37 / 29 | 2.21 / 28 | 2.26 / 28 | 2.08 / 17 |

## Project Structure

```text
MRLN-main/
├── Baselines/                            # Baseline evaluation adapters
│   ├── README.md
│   ├── __init__.py
│   ├── _aligned.py
│   ├── _rare_source.py
│   ├── main_COGNet.py
│   ├── main_CausalMed.py
│   ├── main_GAMENet.py
│   ├── main_LEAP.py
│   ├── main_MRDTR.py
│   ├── main_MoleRec.py
│   ├── main_RAREMed.py
│   ├── main_RETAIN.py
│   └── main_SafeDrug.py
├── datas/                                # Synthetic samples only
│   ├── README.md                         # Sample sizes and visit example
│   ├── mimic-iii-rare/
│   │   ├── ddi_A_final.pkl
│   │   ├── diag_proc_ccs.pkl
│   │   ├── records_final.pkl
│   │   └── voc_final.pkl
│   ├── mimic-iii/
│   │   ├── ddi_A_final.pkl
│   │   ├── diag_proc_ccs.pkl
│   │   ├── records_final.pkl
│   │   └── voc_final.pkl
│   ├── mimic-iv-rare/
│   │   ├── ddi_A_final.pkl
│   │   ├── diag_proc_ccs.pkl
│   │   ├── records_final.pkl
│   │   └── voc_final.pkl
│   └── mimic-iv/
│       ├── ddi_A_final.pkl
│       ├── diag_proc_ccs.pkl
│       ├── records_final.pkl
│       └── voc_final.pkl
├── models/                               # MRLN model components
│   ├── __init__.py
│   ├── contrastive_alignment.py          # Cross-granularity contrastive loss
│   ├── drug_decoder.py                   # Medication prediction and historical reuse
│   ├── mrl_net.py                        # MRLN
│   └── multi_granularity_encoder.py      # ICD and clinical-category encoders
├── preprocess/                           # Data preparation
│   ├── README.md
│   └── prepare.py                        # Full and Rare cohort construction
├── tests/                                # Tests with synthetic visits
│   └── test_release.py
├── utils/                                # Shared utilities
│   ├── __init__.py
│   ├── data_loader.py                    # Patient records and data splits
│   ├── evaluation.py                     # Shared evaluation procedure
│   ├── losses.py                         # Focal loss
│   ├── memory_bank.py                    # Hard negative sampling
│   ├── metrics.py                        # Evaluation metrics
│   └── rarity.py                         # Full-trained to Rare-test selection
├── README.md
├── config.py                             # Model and training parameters
├── evaluate_baseline.py                  # Baseline evaluation
├── requirements.txt                      # Python dependencies
└── train_mrln.py                         # MRLN training and evaluation
```

## Datasets

### Synthetic samples

Each Full example contains 24 fictional patients and 72 visits. Each Rare example contains 6 of those patients and 18 visits. The four directories under `datas/` include synthetic records, vocabularies, category mappings and drug interaction matrices. See the [example visits](datas/README.md#example-visits) for the record format.

To check the pipeline on CPU, run one epoch and evaluate the saved sample checkpoint.

```bash
python train_mrln.py --dataset mimic-iii --device cpu --epochs 1
python train_mrln.py --dataset mimic-iii --device cpu --mode evaluate --full-to-rare
```

Sample scores are for software checks only and cannot reproduce the paper's results. Each dataset uses the following files.

| File | Contents |
| --- | --- |
| `records_final.pkl` | Patient visits with diagnosis, procedure and medication indices |
| `voc_final.pkl` | Diagnosis, procedure and medication vocabularies |
| `diag_proc_ccs.pkl` | Mappings from ICD codes to clinical categories |
| `ddi_A_final.pkl` | Drug–drug interaction matrix in medication vocabulary order |

### Study datasets

To prepare the study cohorts from authorized MIMIC files, follow the [preprocessing guide](preprocess/README.md) and run [prepare.py](preprocess/prepare.py). The commands below keep the clinical files outside the sample directories.

```bash
python preprocess/prepare.py --dataset mimic-iii --raw ../mrln-local/raw/mimic-iii --resources ../mrln-local/raw/maps --output ../mrln-local/processed
python preprocess/prepare.py --dataset mimic-iv --raw ../mrln-local/raw/mimic-iv --resources ../mrln-local/raw/maps --output ../mrln-local/processed
```

For each Rare dataset, we calculate the average inverse document frequency (IDF) of diagnosis and procedure codes for each patient in the eligible cohort. We select the highest-scoring quarter before splitting patients into training, validation and test sets.

## Usage

### Training

By default, [train_mrln.py](train_mrln.py) reads the synthetic examples under `datas/`. To run the study experiments, pass the matching `--data-dir` to both training and evaluation. For example, use `--data-dir ../mrln-local/processed/mimic-iii` for MIMIC-III.

```bash
python train_mrln.py --dataset mimic-iii
python train_mrln.py --dataset mimic-iv
python train_mrln.py --dataset mimic-iii-rare
python train_mrln.py --dataset mimic-iv-rare
```

We split patients in a 4:1:1 ratio for training, validation and testing. In the stored patient order, the first two thirds form the training set, the next slice forms the test set and the remaining patients form the validation set. All visits of a patient stay together.

The script selects the checkpoint with the highest validation PRAUC, using Jaccard to break ties. It then evaluates that checkpoint on the test set. The default output directory is `outputs/<dataset>/<cohort digest>/`, which contains `validation.csv`, `best.pt` and `test/MRLN.csv`.

### Configuration

Edit [config.py](config.py) to change the default parameters.

| Parameter | Value |
| --- | --- |
| Embedding dimension | 64 |
| Transformer layers / attention heads | 1 / 2 |
| Optimizer / learning rate | Adam / 0.0001 |
| Epochs / patients per batch | 50 / 1 |
| Focal loss α and γ | 0.5 and 0.5 |
| Contrastive loss weight λ | 0.05 |
| Temperature τ | 0.07 |
| Memory bank size / candidate pool / hard negatives | 512 / 32 / 4 |
| Prediction threshold | 0.5 |
| Random seed | 1203 |

Use `--device cpu` to run on CPU, `--data-dir` to specify a processed dataset and `--out` to choose an output directory.

### Evaluation

To evaluate an existing model, use the selected checkpoint for the dataset or specify a compatible file with `--checkpoint`.

```bash
python train_mrln.py --dataset mimic-iii-rare --mode evaluate
python train_mrln.py --dataset mimic-iv-rare --mode evaluate
```

We report Jaccard, PRAUC, F1, DDI rate and the average number of recommended medications. The evaluator includes medications with probabilities of at least 0.5. Use the [baseline evaluation script](evaluate_baseline.py) to score baseline predictions on the same patients.

### Full-trained to Rare-test

Use the Full checkpoint and its original vocabulary. Only Full-Train patients contribute to the IDF values and the 75th-percentile cutoff. Apply both to Full-Test and evaluate the selected patients without retraining.

```bash
python train_mrln.py --dataset mimic-iii --mode evaluate --full-to-rare
python train_mrln.py --dataset mimic-iv --mode evaluate --full-to-rare
```

The script saves the selected patient indices, IDF values, patient scores and cutoff under `selection/`.

### Additional Evaluation

Use `frequency` to replay memory-bank sampling for 50 passes with frozen weights. Use `permutation` to evaluate five within-visit code permutations while preserving visit order.

```bash
python train_mrln.py --dataset mimic-iii-rare --mode frequency
python train_mrln.py --dataset mimic-iii-rare --mode permutation
```

To check the installation with synthetic visits, run the tests from the project root.

```bash
python -m unittest discover -s tests -v
```

## Model Architecture

### Multi-granularity Encoder

The ICD and clinical-category branches share Transformer encoders for diagnoses and procedures. Masked attention pooling excludes padding and aggregates valid tokens separately for each modality. The two summaries are concatenated and passed through a shared nonlinear projection (128 → 512 → 512 → 128).

### Contrastive Alignment

Each ICD visit representation is paired with its clinical-category representation. The memory bank stores 512 normalized, 128-dimensional vectors and updates after each patient. From 32 sampled candidates, MRLN excludes visits whose diagnosis and procedure category sets both match the current visit. It then selects the four most similar remaining candidates by cosine similarity.

### Drug Decoder

Matching Enhancement uses a signed tanh gate to weight medications from earlier visits. At the first visit, the model relies on current diagnoses and procedures. The decoder adds the two branches' medication logits and applies a sigmoid to obtain the final probabilities.
