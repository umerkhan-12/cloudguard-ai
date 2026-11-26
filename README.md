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

The app then shows the rules, XGBoost and TF-IDF models live. The repository already contains
the results of the Colab GPU run (`results/`), so the dashboard also shows CodeBERT and the
LoRA-tuned LLM. Their model files are too large for git, so on the scanner pages they appear
as recorded predictions for the dataset samples rather than running live.

## GPU training on Google Colab

1. `python scripts/make_colab_bundle.py` creates `cloudguard_colab.zip` (64 KB).
2. Open `notebooks/CloudGuard_Colab_Training.ipynb` in Colab, set
   `Runtime > Change runtime type > T4 GPU`, then `Runtime > Run all`.
3. Upload `cloudguard_colab.zip` when cell 2 asks.
4. The last cell downloads `cloudguard_results.zip`. Import it:
   `python scripts/import_colab_results.py path\to\cloudguard_results.zip`
5. Restart the app. The "Fine-tuning" tab and the extra verdict cards are now filled in.

The notebook downloads the datasets itself, including the 100 MB Terraform train split
that the quick local run skips. A full executed copy of the run that produced the results below
is kept in `notebooks/CloudGuard_Colab_Training_executed.ipynb` (T4 GPU, outputs included).

## Results

Everything below comes from the files in `results/`: classical models and rules trained on
Colab (CPU part), CodeBERT and the LoRA LLM trained on a Colab T4 GPU. One run each, one seed.

**IAM, "is this policy misconfigured?"** Test split: 148 policies, 45 misconfigured.
"Tags" = macro-F1 over the 11 vulnerability types. "Challenge" = 40 hand-written policies in
styles the training data never used. "CV" = 5-fold cross-validation over all 1,000 policies
(only run for the cheap models).

| System | Macro-F1 (95% CI) | Precision | Recall | Tags | CV | Challenge |
|---|---|---|---|---|---|---|
| Hybrid (rules + XGBoost) | 0.992 (0.97-1.00) | 1.00 | 0.98 | 0.930 | 0.986 | 0.848 |
| Fine-tuned CodeBERT | 0.992 (0.97-1.00) | 1.00 | 0.98 | 0.562 | - | 0.716 |
| Qwen2.5-Coder-1.5B + LoRA | 0.992 (0.97-1.00) | 1.00 | 0.98 | 0.716 | - | 0.825 |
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
| Fine-tuned CodeBERT | 0.918 | 0.87 | 0.98 | 0.789 | 20,000 files, 3 epochs |
| Lightweight rules (36 checks) | 0.917 | 0.95 | 0.87 | **0.948** | nothing |

Measured on a T4: IAM CodeBERT 1.5 min, Terraform CodeBERT 27 min, LoRA 6.8 min (it trains
4.4M of 1,548M parameters, 0.28%).

## What the results say

1. **Naive rules are useless, expert rules are strong.** Flagging every wildcard gives 43
   false alarms on 148 policies, because safe policies contain a harmless `Deny s3:*`.
   Eleven careful checks reach 0.984 with zero false alarms.
2. **On the verdict, the top systems are statistically tied.** Hybrid, CodeBERT and the LoRA
   LLM all score 0.992 and all miss the *same single policy* (`data-sandbox-user-4791`, a
   removed-guardrail case that looks like a compliant policy). XGBoost and the rules score
   0.984. The confidence intervals overlap completely, so there is no winner on this test
   split. Cross-validation gives XGBoost a small edge over the rules (0.985 vs 0.965).
3. **Fine-tuning a small LLM works, and the numbers show it.** Out of the box the base model
   answers "misconfigured" with all 11 vulnerability tags for every policy (macro-F1 0.233).
   After 7 minutes of LoRA training it reaches 0.992 and 100% valid JSON answers.
4. **But the fine-tuned models explain worse than they judge.** Their *which flaw* scores are
   well below the cheap models (CodeBERT 0.562, LoRA 0.716, XGBoost 0.937), and the hardest
   flaws ("no MFA on privileged operations", "guardrail conditions removed") are nearly
   missed by them. The learned feature and text models do better on "no MFA" (XGBoost 1.00,
   TF-IDF 0.93, rules 0.40); "guardrail conditions removed" stays hard for everyone (0.40-0.46
   for rules, XGBoost and TF-IDF, 0.28 CodeBERT, 0.00 LoRA).
5. **Rules generalise best.** On 40 hand-written policies in unseen styles the rules score
   0.900, LoRA and XGBoost 0.825, TF-IDF 0.744, CodeBERT 0.716 (9 false alarms out of 20 safe
   policies). Models learned the generator's templates; rules encode the security idea.
6. **The dataset leaks its labels.** 275 of 300 misconfigured policies contain a statement
   named after its flaw (`AdminAccess`, `PassAnyRole` ...). A model that sees only those names
   scores 0.967, higher than an honest text model (0.951). All models here are trained and
   tested with statement names removed and statement order normalised.
7. **On Terraform the scanner labels favour rules, but more data helps the text model.** On
   the shared rule IDs the hand-written checks match the scanner best (0.948). TF-IDF trained
   on 40,000 files is best at "is anything wrong" (0.941). CodeBERT is behind: 44% of the test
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

- The IAM dataset is synthetic and template-based. High scores show a model learned the
  generator, not that it would catch real incidents.
- About 13 misconfigured policies look identical to compliant ones, so 100% is unreachable.
- 45 misconfigured policies in the test split means wide confidence intervals.
- The challenge set is small (40) and written by the same person who wrote the rules.
- The Terraform rule engine reads text without resolving variables or modules; CodeBERT
  truncates long files to 512 tokens.
- CodeBERT and the LoRA LLM were each trained once with one seed, so differences of one or
  two points between them and the other systems are within noise.
- The zero-shot LLM result comes from an earlier Colab pass; the LoRA result from a second pass
  with the same model and prompt but a smaller training micro-batch (2 x 4 instead of 4 x 2).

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
notebooks/            the Colab notebook, plus an executed copy of the run that made the results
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
