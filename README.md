# CloudGuard AI

Detect risky AWS IAM policies and Terraform configurations with machine learning, then
compare the models against security rules.

Gen AI course project. It has four kinds of detector, one evaluation shared by all of them,
and a GUI for the demo.

| Detector | What it is | Trains on |
|---|---|---|
| Security rules | 11 IAM checks + 36 Terraform checks, hand-written, with fix advice | nothing |
| Classical ML | XGBoost on 39 engineered features; TF-IDF + logistic regression | CPU, seconds |
| Fine-tuned encoder | CodeBERT with a multi-task head (verdict + which flaw) | Colab GPU |
| Generative LLM | Qwen2.5-Coder + LoRA, generates the audit as JSON; compared with zero-shot | Colab GPU |
| Hybrid | flagged if either the rules or XGBoost flag it | - |

## Quick start (your PC, no GPU needed)

```bash
pip install -r requirements.txt
```
```bash
python -m cloudguard.download
```
```bash
python -m cloudguard.train_classical --task all
```
```bash
streamlit run app/streamlit_app.py
```

The app then shows the rules, XGBoost and TF-IDF models live. The CodeBERT and LLM rows
appear after the Colab step.

## GPU training on Google Colab

1. `python scripts/make_colab_bundle.py` creates `cloudguard_colab.zip` (64 KB).
2. Open `notebooks/CloudGuard_Colab_Training.ipynb` in Colab, set
   `Runtime > Change runtime type > T4 GPU`, then `Runtime > Run all`.
3. Upload `cloudguard_colab.zip` when cell 2 asks.
4. The last cell downloads `cloudguard_results.zip`. Import it:
   `python scripts/import_colab_results.py path\to\cloudguard_results.zip`
5. Restart the app. The "Fine-tuning" tab and the extra verdict cards are now filled in.

The notebook downloads the datasets itself, including the 100 MB Terraform train split
that the quick local run skips.

## Results so far (local run, CPU)

IAM, "is this policy misconfigured?" Test split: 148 policies, 45 misconfigured.

| System | Macro-F1 (95% CI) | Precision | Recall | 5-fold CV macro-F1 | Challenge set macro-F1 |
|---|---|---|---|---|---|
| Hybrid (rules + XGBoost) | 0.992 (0.97-1.00) | 1.00 | 0.98 | 0.987 | 0.848 |
| XGBoost | 0.992 (0.97-1.00) | 1.00 | 0.98 | 0.986 | 0.825 |
| Expert rules | 0.984 (0.96-1.00) | 1.00 | 0.96 | 0.966 | **0.900** |
| TF-IDF + logistic regression | 0.951 (0.91-0.98) | 0.98 | 0.89 | 0.959 | 0.744 |
| Naive rules (flag any wildcard) | 0.685 (0.61-0.76) | 0.49 | 0.93 | 0.671 | 0.747 |

Terraform, reproducing the scanner's rule IDs on the gold split (696 unique files).
The models here were trained on only 4,822 files (the eval split); the Colab run uses the
full train split.

| System | Any violation, macro-F1 | Shared 25 rule IDs, micro-F1 |
|---|---|---|
| Lightweight rules (36 checks) | 0.917 | 0.948 |
| TF-IDF + logistic regression | 0.924 | 0.825 |

CodeBERT and LoRA numbers come from the Colab run and are not in this table yet.

## What the results say

1. **Naive rules are useless, expert rules are strong.** Flagging every wildcard gives 43
   false alarms on 148 policies, because safe policies contain a harmless `Deny s3:*`.
   Eleven careful checks reach 0.984 with zero false alarms.
2. **ML edges the rules on the dataset's own test set**, mostly on the two flaws that depend
   on context ("no MFA on privileged operations": rules F1 0.40, XGBoost 1.00). The
   confidence intervals overlap, so on the test split alone this is not significant; the
   cross-validation gap (0.986 vs 0.966) is the firmer evidence.
3. **Rules generalise better.** On 40 hand-written policies in styles the training data never
   used, rules score 0.90, XGBoost 0.83, the text model 0.74. Models learned the generator's
   templates; rules encode the security idea.
4. **The dataset leaks its labels.** 275 of 300 misconfigured policies contain a statement
   named after its flaw (`AdminAccess`, `PassAnyRole` ...). A model that sees only those
   names scores 0.967, higher than an honest text model (0.951). All models here are
   trained and tested with statement names removed and statement order normalised.
5. **On Terraform the rules have a home advantage**: the labels were produced by rule-based
   scanners, so a model can imitate them but cannot be shown to beat them on this data.

## Keeping the comparison fair

- Statement names (`Sid`) removed; statement order normalised.
- Duplicate-safe split: identical policies (35 duplicates) never straddle train and test.
- Same test rows and the same metric code for every system (`cloudguard/report.py`).
- Thresholds tuned on validation data only; bootstrap confidence intervals; 5-fold CV.
- Training files that also occur in the Terraform gold set are dropped.
- The rule engine was frozen before the challenge set was written.

## Limits

- The IAM dataset is synthetic and template-based. High scores show a model learned the
  generator, not that it would catch real incidents.
- About 13 misconfigured policies look identical to compliant ones, so 100% is unreachable.
- 45 misconfigured policies in the test split means wide confidence intervals.
- The challenge set is small (40) and written by the same person who wrote the rules.
- The Terraform rule engine reads text without resolving variables or modules; CodeBERT
  truncates long files to 512 tokens.
- The CodeBERT and LoRA training code was dry-run on CPU with toy models only. The real
  runs happen on Colab.

## Project layout

```
cloudguard/
  config.py           paths, label lists, dataset URLs
  download.py         fetch the public datasets
  iam_data.py         load, clean (Sid removal), split
  iam_features.py     39 engineered features
  iam_rules.py        11 expert checks + the naive baseline
  tf_data.py          Terraform CSV loading and label space
  tf_rules.py         36 Terraform checks mapped to tfsec rule IDs
  textmodel.py        TF-IDF + logistic regression, portable save format
  metrics.py          precision, recall, macro-F1, PR-AUC, bootstrap CI
  report.py           one result JSON per system
  train_classical.py  rules + XGBoost + TF-IDF + leakage test + cross-validation
  train_encoder.py    CodeBERT fine-tuning (GPU)
  train_lora.py       LoRA fine-tuning of a code LLM (GPU)
  predict.py          inference used by the GUI
app/streamlit_app.py  the GUI
notebooks/            the Colab notebook
scripts/              bundle, import, challenge-set and notebook builders
tests/                16 unit tests (python -m pytest tests -q)
data/ood/             the hand-written challenge set
results/              one JSON per system (read by the GUI)
```

## Demo script for the presentation

1. **Overview page**: the four detectors and the headline numbers.
2. **IAM policy scanner**, pick a misconfigured test sample: every detector agrees, the rule
   table gives the fix, the chart shows what XGBoost looked at.
3. Same page, `Challenge set`, pick `partial-wildcards`: every detector misses it. Then
   `self-service-credentials`: the rules raise a false alarm. This is the honest part.
4. `Paste my own`, type `"Action": "*"` and watch the verdicts flip live.
5. **Terraform scanner**: a gold sample, rule-by-rule table against the scanner's labels.
6. **Results page**: headline, per-vulnerability heatmap, unseen styles, label leakage,
   fine-tuning (before/after LoRA).

## Data

- AWS IAM Policy Configuration Profiles Dataset for Cloud Misconfiguration Detection,
  O. Q. Shubho, Mendeley Data, v1, 2026. DOI 10.17632/3pddspdv4v.1. CC BY 4.0.
- IaC Violation Detection, github.com/ManassehV2/IaC_Violation_Detection (Terraform files
  labelled with tfsec / Terrascan rule IDs).
- Rule titles from the Aqua Vulnerability Database (avd.aquasec.com).
