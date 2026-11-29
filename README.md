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

**Data.** Synthetic IAM policies (Mendeley Data), real Terraform from GitHub (labelled by tfsec and
Terrascan), and **real IAM policies harvested from those Terraform files** and labelled by the
scanner's wildcard rule. Models are trained and tested on the real data as well as the synthetic set.

**Submission documents** (report, proposal, references) are in [`docs/`](docs/); all datasets are in
[`data/`](data/README.md); the executed Colab notebooks are in [`notebooks/`](notebooks/).

## Live demo

**https://cloudguardai.streamlit.app**

The GUI is deployed on Streamlit Community Cloud from this repository (`app/streamlit_app.py`,
`requirements.txt`). Rules, XGBoost and TF-IDF run live there; CodeBERT and the LoRA model are
shown as their recorded predictions. GPU training needs `pip install -r requirements-train.txt`.

How to use it: open **IAM policy scanner** or **Terraform scanner**, then pick a sample, paste
your own, or choose **Upload a file** (`.json` policies, one or more `.tf` files). The scan runs
right away. A coloured verdict at the top says whether the input looks safe, risky, or whether
the detectors disagree, and gives the first fix. Each scan can be downloaded as JSON. Files to
try are in [`examples/`](examples/).

## Quick start (your PC, no GPU needed)

```bash
pip install -r requirements.txt
```
```bash
python -m cloudguard.download --tf-train
```
```bash
python -m cloudguard.train_classical --task all
```
Real data track (builds the real IAM dataset from the Terraform files, then trains on it):
```bash
python -m cloudguard.real_iam
```
```bash
python -m cloudguard.train_real
```
```bash
streamlit run app/streamlit_app.py
```

The app then shows the rules, XGBoost and TF-IDF models live. The repository already contains
the results of the Colab GPU run (`results/`), so the dashboard also shows CodeBERT and the
LoRA-tuned LLM. Their model files are too large for git, so on the scanner pages they appear
as recorded predictions for the dataset samples rather than running live.

## GPU training on Google Colab

1. `python scripts/make_colab_bundle.py` creates `cloudguard_colab.zip` (about 80 KB).
2. Open `notebooks/CloudGuard_Colab_Training.ipynb` in Colab, set
   `Runtime > Change runtime type > T4 GPU`, then `Runtime > Run all`.
3. Upload `cloudguard_colab.zip` when cell 3 asks. Allow Google Drive access if it asks
   (results are kept there, so a disconnected session loses nothing).
4. The last cell downloads `cloudguard_results.zip`. Import it:
   `python scripts/import_colab_results.py path\to\cloudguard_results.zip`
5. Restart the app. The dashboard now shows every trained system.

The notebook downloads the datasets and builds the real-policy dataset itself. It runs about
**3.5-4 hours** on a T4 with 3 seeds (about 1.5 hours with `SEEDS = [0]`). Every step is skipped
if its result already exists, and a failing step stops the notebook with a red message, so
re-running after a disconnect resumes where it stopped.

What this notebook *can* train (3 seeds each, mean and spread reported). **Only part of it was
run for the submitted results**, see below:

| Step | Model | Data |
|---|---|---|
| 6 | CodeBERT, plain and with the rare-flaw boost | synthetic IAM |
| 7 | CodeBERT | **real** IAM |
| 8 | CodeBERT with 4 windows per file (nothing truncated) | Terraform |
| 9 | Qwen2.5-Coder + LoRA, plain and boosted, zero-shot baseline in the same pass | synthetic IAM |
| 10 | Qwen2.5-Coder + LoRA, zero-shot baseline in the same pass | **real** IAM |

**Runs that produced the results in this repository**

| Notebook | What ran |
|---|---|
| `notebooks/CloudGuard_Colab_Training_final_run.ipynb` | **The final run (29 Nov 2026), source of every GPU number below.** Tesla T4, seed 42, one seed. Classical models, CodeBERT on synthetic IAM, CodeBERT on Terraform (one 512-token window), Qwen2.5-Coder + LoRA with its zero-shot baseline. All outputs are kept in the notebook. |
| `notebooks/CloudGuard_Colab_Training_executed.ipynb` | The first run (26 Nov 2026), same steps; superseded by the final run. |

The final run used a version of the notebook adjusted by Ali (pinned package versions, a LoRA
start-up check, model export). It did **not** run the extra steps of the v2 notebook: 3 seeds,
CodeBERT and LoRA on the real IAM policies, the Terraform window model and the rare-flaw boost.
Those remain available in `notebooks/CloudGuard_Colab_Training.ipynb` but have no results.

## Results

Everything below comes from the files in `results/`, produced by the final Colab run: classical
models and rules on the Colab CPU, CodeBERT and the LoRA LLM on a Tesla T4 GPU. One run each,
seed 42.

**IAM, "is this policy misconfigured?"** Test split: 148 policies, 45 misconfigured.
"Tags" = macro-F1 over the 11 vulnerability types. "Challenge" = 40 hand-written policies in
styles the training data never used. "CV" = 5-fold cross-validation over all 1,000 policies
(only run for the cheap models).

| System | Macro-F1 (95% CI) | Precision | Recall | Tags | CV | Challenge |
|---|---|---|---|---|---|---|
| Hybrid (rules + XGBoost) | 0.992 (0.97-1.00) | 1.00 | 0.98 | 0.930 | 0.986 | 0.848 |
| Fine-tuned CodeBERT | 0.992 (0.97-1.00) | 1.00 | 0.98 | 0.618 | - | 0.771 |
| Qwen2.5-Coder-1.5B + LoRA | 0.992 (0.97-1.00) | 1.00 | 0.98 | 0.757 | - | 0.850 |
| XGBoost | 0.984 (0.96-1.00) | 1.00 | 0.96 | 0.937 | 0.985 | 0.825 |
| Expert rules (11 checks) | 0.984 (0.96-1.00) | 1.00 | 0.96 | 0.873 | 0.965 | **0.900** |
| TF-IDF + logistic regression | 0.951 (0.91-0.98) | 0.98 | 0.89 | 0.794 | 0.959 | 0.744 |
| Naive rules (flag any wildcard) | 0.685 (0.61-0.76) | 0.49 | 0.93 | - | 0.670 | 0.747 |
| Qwen2.5-Coder-1.5B zero-shot | 0.233 (0.19-0.27) | 0.30 | 1.00 | 0.111 | - | 0.333 |

**Terraform**, reproducing the scanner's findings on the gold split (696 unique files).
"Shared rules" = the 25 rule IDs that both our checks and the models cover.

| System | Any violation, macro-F1 | Precision | Recall | Shared rules, micro-F1 | Trained on |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | **0.941** | 0.92 | 0.95 | 0.892 | 40,000 files |
| Fine-tuned CodeBERT | 0.921 | 0.88 | 0.96 | 0.789 | 20,000 files, 3 epochs |
| Lightweight rules (36 checks) | 0.917 | 0.95 | 0.87 | **0.948** | nothing |

Measured on a T4: IAM CodeBERT 1.5 min, Terraform CodeBERT 28 min, LoRA 7.1 min (it trains
4.4M of 1,548M parameters, 0.28%).

## Real-data results (IAM policies from real GitHub Terraform)

**How the data was made.** 47,391 real Terraform files (train, eval and gold splits of the IaC
Violation Detection dataset) were searched for IAM policies: JSON heredocs, `jsonencode(...)`
and `aws_iam_policy_document` blocks that a policy resource uses. 6,779 were parsed. The label is
the scanner's verdict for the wildcard rule (tfsec/Trivy AVD-AWS-0057), and it is only kept
where it can be attributed to one policy:

- file with no finding -> every policy in it is a negative;
- file with a finding -> a positive only if the file holds exactly one policy;
  3,792 flagged policies in multi-policy files were dropped.

After removing duplicates and 46 policies whose copies carried conflicting labels: **1,970 unique
policies, 1,142 flagged**. The split is grouped by policy *shape* (same actions, same kind of
resources, any names), so near-identical copies never straddle train and test:
1,380 train / 295 validation / 295 test (171 flagged in the test set). Statement names and the
way the policy was written (JSON string, list, scalar) are normalised, so a model cannot tell
the source from the formatting.

| System (test split, 295 policies) | Macro-F1 (95% CI) | Precision | Recall | PR-AUC | 5-fold CV |
|---|---|---|---|---|---|
| XGBoost trained on real policies | **0.775** (0.72-0.82) | 0.77 | 0.90 | 0.89 | 0.763 |
| TF-IDF + LR trained on real policies | 0.766 (0.71-0.82) | 0.78 | 0.85 | 0.87 | 0.753 |
| Expert rules (wildcard checks) | 0.753 (0.70-0.81) | 0.78 | 0.83 | - | 0.726 |
| XGBoost trained on SYNTHETIC policies | 0.750 (0.70-0.80) | 0.76 | 0.88 | 0.74 | - |
| Naive rules (flag any wildcard) | 0.705 (0.65-0.76) | 0.71 | 0.91 | - | 0.691 |
| TF-IDF + LR trained on SYNTHETIC policies | 0.634 (0.58-0.69) | 0.76 | 0.54 | 0.71 | - |

PR-AUC is only given for systems that output a ranked score; rules give a yes/no answer.
CodeBERT and the LoRA LLM were not trained on the real policies: those notebook steps were not run.

**Selection caveat.** The 15 extra "wildcard position" features of the real-data XGBoost model were
designed after reading disagreements between a plain wildcard check and the scanner on policies
that included the test split, and the second feature set was kept over the first because it scored
higher on the test split (0.775 vs 0.679 with the base features only). The XGBoost number above, and its
cross-validation score (which uses the same features), are therefore somewhat optimistic. The TF-IDF
model and the rules involved no such selection.

**What this shows**

1. **Real data is much harder than the synthetic set** (0.63-0.78 instead of 0.95-0.99). The
   likely reasons: the label is a scanner's verdict with exceptions (in a dozen disagreements we
   read, `*` on actions that cannot be scoped to a resource was tolerated, while wildcards in the
   region or account part of an ARN were flagged), the label sometimes depends on whether the scanner
   could resolve Terraform references, and the file-level label cannot always be attributed to one
   policy. We did not measure how much each reason contributes.
2. **Learned models beat the rules, modestly.** Trained on real policies, XGBoost and TF-IDF reach
   0.77 against 0.75 for the expert rules; the gap is larger in cross-validation (0.763 and 0.753 vs
   0.726). The confidence intervals overlap on a test set of 295 policies, and the XGBoost margin is
   subject to the selection caveat above, so treat this as "about the same, slightly better".
3. **Training on synthetic data transfers partly.** XGBoost trained only on synthetic policies
   scores 0.750 on real ones (about the same as the rules); the synthetic TF-IDF model drops to 0.634.
4. **Naive wildcard matching** is the weakest rule-based option (0.705), as on the synthetic data.

## What the results say

1. **Naive rules are useless, expert rules are strong.** Flagging every wildcard gives 43
   false alarms on 148 policies, because safe policies contain a harmless `Deny s3:*`.
   Eleven careful checks reach 0.984 with zero false alarms.
2. **On the verdict, the top systems are statistically tied.** Hybrid, CodeBERT and the LoRA
   LLM all score 0.992: no false alarms and one missed policy each. XGBoost and the rules score
   0.984. The confidence intervals overlap completely, so there is no winner on this test
   split. Cross-validation gives XGBoost a small edge over the rules (0.985 vs 0.965).
3. **Fine-tuning a small LLM works, and the numbers show it.** Out of the box the base model
   answers "misconfigured" with all 11 vulnerability tags for every policy (macro-F1 0.233).
   After 7 minutes of LoRA training it reaches 0.992 and 100% valid JSON answers.
4. **But the fine-tuned models explain worse than they judge.** Their *which flaw* scores are
   well below the cheap models (CodeBERT 0.618, LoRA 0.757, XGBoost 0.937), and the hardest
   flaws ("no MFA on privileged operations", "guardrail conditions removed") are nearly
   missed by them (no MFA: CodeBERT 0.22, LoRA 0.36). The learned feature and text models do better on "no MFA" (XGBoost 1.00,
   TF-IDF 0.93, rules 0.40); "guardrail conditions removed" stays hard for everyone (0.40-0.46
   for rules, XGBoost and TF-IDF, 0.10 CodeBERT, 0.00 LoRA).
5. **Rules generalise best.** On 40 hand-written policies in unseen styles the rules score
   0.900, LoRA 0.850, the hybrid 0.848, XGBoost 0.825, CodeBERT 0.771 (7 false alarms out of 20
   safe policies), TF-IDF 0.744. Models learned the generator's templates; rules encode the security idea.
6. **The dataset leaks its labels.** 275 of 300 misconfigured policies contain a statement
   named after its flaw (`AdminAccess`, `PassAnyRole` ...). A model that sees only those names
   scores 0.967, higher than an honest text model (0.951). All models here are trained and
   tested with statement names removed and statement order normalised.
7. **On Terraform the scanner labels favour rules, but more data helps the text model.** On
   the shared rule IDs the hand-written checks match the scanner best (0.948). TF-IDF trained
   on 40,000 files is best at "is anything wrong" (0.941). CodeBERT is behind (0.921): 44% of the test
   files are longer than its 512-token window, and it saw 20,000 files for 3 epochs. The
   labels were produced by rule-based scanners, so a model can imitate them but cannot be
   shown to beat them on this data.

## Keeping the comparison fair

- Statement names (`Sid`) removed; statement order normalised.
- Duplicate-safe split: identical policies (35 duplicates) never straddle train and test.
- Same test rows and the same metric code for every system (`cloudguard/report.py`).
- Thresholds tuned on validation data only; bootstrap confidence intervals; 5-fold CV.
- Training files that also occur in the Terraform gold set are dropped.
- The rule engine was frozen before the challenge set was written.

## Limits

- The real-policy label is a *scanner's* verdict about wildcards only, not a human audit and not a
  judgement about every kind of misconfiguration. Models are scored on how well they reproduce it.
- Real policies are biased towards simple files: flagged policies in multi-policy files are dropped
  because the label cannot be attributed to one of them.
- The IAM dataset is synthetic and template-based. High scores show a model learned the
  generator, not that it would catch real incidents.
- About 13 misconfigured policies look identical to compliant ones, so 100% is unreachable.
- 45 misconfigured policies in the test split means wide confidence intervals.
- The challenge set is small (40) and written by the same person who wrote the rules.
- The Terraform rule engine reads text without resolving variables or modules; CodeBERT
  truncates long files to 512 tokens.
- CodeBERT and the LoRA LLM were each trained once with one seed (42), so differences of one or
  two points between them and the other systems are within noise.
- The neural models were not trained on the real IAM policies, so the real-data comparison covers
  rules and classical models only.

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
  hcl_value.py        small parser for HCL values (policies inside Terraform)
  real_iam.py         harvest real IAM policies from Terraform, label them, split by shape
  specs.py            which IAM dataset a run is about (synthetic or real)
  seeds.py            per-seed results -> mean and spread
  colab.py            helpers for the notebook (run a step, stop on failure, Drive)
  textmodel.py        TF-IDF + logistic regression, portable save format
  metrics.py          precision, recall, macro-F1, PR-AUC, bootstrap CI
  report.py           one result JSON per system
  train_classical.py  rules + XGBoost + TF-IDF + leakage test + cross-validation
  train_real.py       the same for real IAM policies, plus synthetic-to-real transfer
  train_encoder.py    CodeBERT fine-tuning: seeds, Terraform windows, rare-flaw boost (GPU)
  train_lora.py       LoRA fine-tuning of a code LLM: seeds, real data, zero-shot baseline (GPU)
  predict.py          inference used by the GUI
app/streamlit_app.py  the GUI
notebooks/            the Colab notebook, plus executed copies of the runs that made the results
docs/                 project proposal, final report, references
data/                 all datasets (see data/README.md)
scripts/              bundle, import, challenge-set and notebook builders
tests/                31 unit tests (python -m pytest tests -q)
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
6. **Real IAM scanner**: a policy written by a real engineer, the scanner's verdict, and
   where the rules and models disagree with it.
7. **Results page**: headline, per-vulnerability heatmap, unseen styles, label leakage,
   fine-tuning (before/after LoRA), and the **Real data** tab (synthetic vs real, transfer).

## Data

- AWS IAM Policy Configuration Profiles Dataset for Cloud Misconfiguration Detection,
  O. Q. Shubho, Mendeley Data, v1, 2026. DOI 10.17632/3pddspdv4v.1. CC BY 4.0.
- IaC Violation Detection, github.com/ManassehV2/IaC_Violation_Detection (Terraform files
  labelled with tfsec / Terrascan rule IDs).
- Rule titles from the Aqua Vulnerability Database (avd.aquasec.com).
