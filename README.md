# Synthetic sample data

All records, vocabulary entries, category mappings and interaction matrices in this directory are fictional. The directory names match the MRLN command-line options. No patient records were sampled from MIMIC.

| Directory | Patients | Visits | Train | Test | Validation |
| --- | ---: | ---: | ---: | ---: | ---: |
| [mimic-iii](mimic-iii/) | 24 | 72 | 16 | 4 | 4 |
| [mimic-iii-rare](mimic-iii-rare/) | 6 | 18 | 4 | 1 | 1 |
| [mimic-iv](mimic-iv/) | 24 | 72 | 16 | 4 | 4 |
| [mimic-iv-rare](mimic-iv-rare/) | 6 | 18 | 4 | 1 | 1 |

Each Rare example contains the highest-scoring quarter of its Full example, selected with the project's patient-level IDF rule. Each directory has its own vocabulary. Full-trained to Rare-test evaluation uses the Full vocabulary and selects from Full-Test using Full-Train statistics.

## Example visits

The first fictional patient in `mimic-iii/records_final.pkl` has two visits. Each visit stores three lists of zero-based indices in diagnosis, procedure and medication order.

```python
[
    [[0, 1], [0, 1], [0, 1]],
    [[2, 3], [2],    [2, 3]]
]
```

Look up the indices in `diag_voc`, `pro_voc` and `med_voc` in `voc_final.pkl`. For example, the first visit contains diagnoses `SYN_III_D00` and `SYN_III_D07`. The same numerical index has a separate meaning in each vocabulary.

`diag_proc_ccs.pkl` maps diagnosis and procedure indices to fictional categories. `ddi_A_final.pkl` is a symmetric matrix with a zero diagonal in medication vocabulary order. Its entries have no clinical meaning.

Use these files to [check the pipeline](../README.md#synthetic-samples). To run the study experiments, follow the [preprocessing guide](../preprocess/README.md) with authorized data and use the resulting cohort directory with `--data-dir`.
