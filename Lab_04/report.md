# Lab 4. Income classification

## Problem

The task is to predict whether annual income exceeds $50,000 using 14 fields from the Adult dataset. Six are numeric, including age, weekly hours and capital gains. Eight are categorical, including education and occupation. I used logistic regression so I could compare two sets of inputs without changing the model.

The higher-income class is less frequent. Accuracy alone can hide a model that misses many positive examples, so I also measured F1 for income above $50,000. The main constraint was to keep the test set separate from every fitted preprocessing step. I fixed the split seed and saved the transformer and a hash of the processed training features so the run can be checked later.

## Checks and preprocessing

OpenML Adult v2 returned 48,842 rows and 15 columns including the label. [Validation](results/validation_report.txt) found no schema or range errors. Workclass had 2,799 missing entries, occupation 2,809 and native country 857. I treated question marks as missing too.

I made a stratified 70/30 split with seed 42 before cleaning. Removing 24 exact training duplicates left 34,165 training rows. All 14,653 test rows stayed in the evaluation. I learned medians, category modes, 1st and 99th percentiles, scaling and one-hot encoding from training data only.

| Features | Accuracy | Positive F1 |
|---|---:|---:|
| Original | 0.8540 | 0.6601 |
| Plus net capital and hours per age | 0.8578 | 0.6696 |

Net capital is gain minus loss. Hours per age divides weekly hours by age minus 16. The minimum age was 17. The changes improved F1 by 0.0095 on this split.

## Label audit

Five identical feature combinations had conflicting labels across [ten rows](results/conflict_audit.csv). I kept them because the available fields cannot establish which label is right.

In the [50-row sample](results/audit_sample_50.csv), ages ranged from 18 to 67 and hours from 4 to 84. Both extremes are allowed. The education names matched their numeric codes. Three records had missing fields. I found no impossible values in the checked ranges. This check cannot verify actual income.

Run from the repository root with `python Lab_04/main.py`. See the [data card](data_card.md), [configuration and hash](results/config.yaml) and [metrics](results/baseline_metrics.csv).
