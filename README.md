# ICML 2026 Reviewer-Only Instructions

This repository is provided **only for ICML 2026 paper review**.

## Data
Download VinDr-CXR from:
`https://physionet.org/content/vindr-cxr/1.0.0/`

Place files in this structure:

```text
data/
  image_labels_train.csv
  image_labels_test.csv
  images/
    train/
      *.jpg
    test/
      *.jpg
```

## Run Experiments
Run all BR baselines (`BR`, `BR-continue`, `BR-finetune`) for 5 seeds across experts `R8`, `R9`, `R10`:

```bash
./run_br_all_experts.sh
```

Optional:

```bash
./run_br_all_experts.sh 5 results/custom_output
```

Run full CLI help:

```bash
python run_exps.py --help
```
