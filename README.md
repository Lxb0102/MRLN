# MRLN

**From Sparse Evidence to Shared Semantics: Robust Medication Recommendation via Multi-Granularity Representation Learning**

MRLN predicts a set of medications for each visit. Each code has a fine ICD view and, where mapped, a clinical-category view. Shared encoders and a visit-level contrastive objective align the two views. A signed gate controls the contribution of previously prescribed medications.

## Quick start

Use Python 3.11 in a clean environment and run commands from this directory. The main model uses PyTorch. External baselines have their own dependencies.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use synthetic visits and require no clinical data or external model repositories.

For clinical experiments, use the four prepared directories under `datas/` if present, or follow the [preprocessing guide](preprocess/README.md). Obtain authorized access through [MIMIC-III v1.4](https://physionet.org/content/mimiciii/1.4/) and [MIMIC-IV v2.2](https://physionet.org/content/mimiciv/2.2/). Keep patient-level records, derived indices and trained models within the authorized environment. Load only trusted local data and checkpoints.

## Train and evaluate

```bash
python train_mrln.py --dataset mimic-iii
python train_mrln.py --dataset mimic-iv
python train_mrln.py --dataset mimic-iii-rare
python train_mrln.py --dataset mimic-iv-rare
```

The default run uses CUDA when available. Pass `--device cpu` to select CPU. Use `--data-dir` to select a different processed directory and `--out` for a separate run. Defaults are relative to the repository. Each run writes `validation.csv`, `best.pt` and `test/MRLN.csv` under `outputs/<dataset>/<cohort digest>/`. Use a separate output directory for a new seed. The checkpoint contains its cohort digest and selected epoch.

| Evaluation | Fit population | Test population |
| --- | --- | --- |
| Full | Full-Train | Full-Test |
| Rare | Train of the independently selected rare cohort | Test of that same cohort |
| Full-trained to Rare-test | Existing Full checkpoint | Selected subset of Full-Test |

The ordered patient slices are Train, Test, Validation. The first two thirds form Train. The first half of the remainder forms Test. Validation uses the rest. All visits of a patient remain together. The validation selection criterion is highest PRAUC with Jaccard as the tie breaker. Test is evaluated after restoring the selected checkpoint.

In the independent Rare setting, preprocessing uses patient-level document frequencies from the eligible cohort, selects the highest-scoring quarter and then splits the selected patients. IDF is used only to form cohorts.

### Frozen evaluation

```bash
python train_mrln.py --dataset mimic-iii-rare --mode evaluate
python train_mrln.py --dataset mimic-iii --mode evaluate --full-to-rare
python train_mrln.py --dataset mimic-iv --mode evaluate --full-to-rare
python train_mrln.py --dataset mimic-iv-rare --mode frequency
python train_mrln.py --dataset mimic-iii-rare --mode permutation
```

These modes use the selected checkpoint from the corresponding run. To use `--checkpoint`, supply weights trained with the same masked attention encoder, vocabulary and clinical-category mappings.

* **Full-trained to Rare-test.** Fit diagnosis and procedure IDF separately on Full-Train as `ln(N_train / patient_df)`. Average over observed code occurrences, skipping unseen codes and assigning zero if none were seen. Keep Full-Test patients at or above the 75th percentile of Full-Train scores. The selection step saves indices, IDF, scores and cutoff in `selection/` and preserves the Full vocabulary, patient order and weights.
* **Frequency.** Replay 50 passes over Train with frozen weights and a persistent memory bank. The CSV reports valid candidate pairs before filtering and selected slots after filtering. Repeated draws count individually. Matches involving two visits with empty diagnosis and procedure sets are also reported separately. Frequencies depend on the supplied clinical-category mappings.
* **Permutation.** Evaluate five seeded permutations of codes within visits. Keep patient order, visit order, treatment history and weights fixed. The run records each score and the sample standard deviation. This checks order invariance at inference.
* **Signed gates.** Test CSVs count negative gates over valid previous visit and drug pairs across both branches. Gates use tanh. No display normalization affects predictions.

### Model details

| Component | Implementation |
| --- | --- |
| Inputs | Distinct ICD and CCS embeddings, 64 dimensions, index zero reserved for padding |
| Encoders | One two-head Transformer layer per modality, shared between fine and coarse views, no positional embeddings |
| Masked attention | Scalar linear scores, softmax across valid tokens only, zero vector for an empty set |
| Shared projection | Concatenate diagnosis and procedure summaries, then 128 → 512 → 512 → 128 with tanh between linear layers |
| Alignment | Paired ICD and CCS representations of the same visit, L2 normalization, temperature 0.07 |
| Bank | 512 detached 128-dimensional CCS vectors, circular replacement after each patient update |
| Sampling | Draw 32 shared candidates with replacement from valid slots. Exclude exact diagnosis **and** procedure set matches before cosine Top-4. Patient identity is used only for counting. |
| Short pools | Sample additional candidates only from eligible slots. If none exist the alignment term for that row is zero. |
| Retrieval | Sum signed medication gates multiplied by observed prescriptions over strictly earlier visits, including all available history. First-visit history is empty. |
| Prediction | Add direct and historical logits in each branch, sum both branches, apply one sigmoid |
| Objective | Equations 13–14, focal loss with alpha and gamma both 0.5, combined as 0.95 × focal + 0.05 × alignment |
| Optimization | Adam, learning rate 0.0001, one patient per step, 50 epochs, seed 1203 |

Use a fixed probability threshold of 0.5, including equality. Report visit-averaged Jaccard, average precision (PRAUC), positive-class F1 including zero hits, mean predicted drug count, and DDI over all unordered predicted drug pairs. DDI is an evaluation metric. The training objective contains no DDI penalty.

See [Baselines](Baselines/README.md) for checkpoint adapters and the external prediction format.
