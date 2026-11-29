# Datasets

Everything the project trains and tests on is in this folder.

| Path | What it is | Source |
|---|---|---|
| `raw/mendeley_iam/` | 1,000 synthetic AWS IAM policies with 11 vulnerability labels | Shubho, *AWS IAM Policy Configuration Profiles Dataset for Cloud Misconfiguration Detection*, Mendeley Data v1, DOI 10.17632/3pddspdv4v.1 (CC BY 4.0) |
| `raw/iac_violation/aws_gold.csv` | 696 real Terraform files, test split | github.com/ManassehV2/IaC_Violation_Detection |
| `raw/iac_violation/aws_eval.csv` | real Terraform files, validation split | same |
| `raw/iac_violation/aws_train.zip` | real Terraform files, training split (zipped: the CSV is 105 MB, above GitHub's 100 MB limit) | same |
| `processed/iam_splits.json` | train / validation / test split of the synthetic IAM policies | made by `cloudguard/iam_data.py` |
| `processed/real_iam.json` | 1,970 real IAM policies harvested from the Terraform files, with labels | made by `python -m cloudguard.real_iam` |
| `processed/real_iam_splits.json` | shape-grouped split of the real policies | same |
| `ood/iam_challenge.json` | 40 hand-written policies in styles the training data never uses | `scripts/build_ood_set.py` |

`python -m cloudguard.download --tf-train` unzips `aws_train.zip` if the CSV is missing, and
downloads anything else that is missing.
