"""Generate notebooks/CloudGuard_Colab_Training.ipynb (run once; the notebook is committed)."""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parent.parent / "notebooks" / "CloudGuard_Colab_Training.ipynb"
cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# CloudGuard AI - GPU training notebook

Detect risky AWS IAM policies and Terraform configurations with ML, and compare the models
against security rules.

**Before you start:** `Runtime > Change runtime type > T4 GPU`, then `Runtime > Run all`.
The only manual step is uploading `cloudguard_colab.zip` when cell 2 asks for it
(create it on your PC with `python scripts/make_colab_bundle.py`).

| Step | What runs | Time on a T4 |
|---|---|---|
| 3 | Download the public datasets | 1-2 min |
| 4 | Rules + XGBoost + TF-IDF (CPU) | 5-10 min (estimate) |
| 5 | Fine-tune CodeBERT on IAM policies | about 2 min (measured) |
| 6 | Fine-tune CodeBERT on Terraform | about 27 min (measured) |
| 7 | LoRA fine-tune a code LLM (generative) | about 7 min training + 2 min scoring per model (measured) |
| 8-9 | Results table and download | 1 min |

To go faster, lower `TF_TRAIN_ROWS` in step 6 or switch `LLM` in step 7 to the 0.5B model.
""")

md("""
> **Note:** a failing `!python` line does **not** stop a Colab notebook. Each training step is
> therefore followed by a `need(...)` check that stops there, at the real failure, if the step's
> result file is missing. If it stops, read the red message and the output of the step above it.
""")

md("## 1. Check the GPU")
code("""
import torch
print("torch", torch.__version__, "| GPU available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > T4 GPU"
print(torch.cuda.get_device_name(0))
""")

md("## 2. Upload the project code\nPick `cloudguard_colab.zip` in the file dialog.")
code("""
import os, zipfile
import shutil
ROOT = "/content/cloudguard_ai"
REUPLOAD = False   # set True after the code changed: drops the old code, asks for the new zip
if REUPLOAD and os.path.exists(f"{ROOT}/cloudguard"):
    shutil.rmtree(f"{ROOT}/cloudguard")      # results/ is kept
if not os.path.exists(f"{ROOT}/cloudguard"):
    from google.colab import files
    uploaded = files.upload()
    name = next(iter(uploaded))
    zipfile.ZipFile(name).extractall(ROOT)
os.chdir(ROOT)
print(sorted(os.listdir(ROOT)))
""")
code("""
!pip -q install peft xgboost
import transformers, peft, xgboost, sklearn
print("transformers", transformers.__version__, "| peft", peft.__version__,
      "| xgboost", xgboost.__version__, "| sklearn", sklearn.__version__)
""")

code("""
import os
def need(*files):
    missing = [f for f in files if not os.path.exists(f)]
    assert not missing, ("This step did not finish - missing " + ", ".join(missing) +
                         ". Scroll up to the output of the step above and read its last error.")
    print("ok:", ", ".join(files))
""")

md("""
## 3. Download the datasets
- **AWS IAM Policy Configuration Profiles** - Mendeley Data, DOI 10.17632/3pddspdv4v.1 (CC BY 4.0)
- **IaC Violation Detection** - github.com/ManassehV2/IaC_Violation_Detection (train / eval / gold)
""")
code("!python -m cloudguard.download --tf-train")
code('need("data/raw/mendeley_iam/02_iam_dataset.csv", "data/raw/iac_violation/aws_train.csv")')

md("""
## 4. Security rules and classical ML (CPU)
Expert rules, naive rules, XGBoost, TF-IDF + logistic regression, the hybrid,
the label-leakage experiment and 5-fold cross-validation.
""")
code("!python -m cloudguard.train_classical --task all --max-train 40000")
code('need("results/iam_xgboost.json", "results/tf_tfidf_lr.json")')

md("""
## 5. Fine-tune CodeBERT on IAM policies (GPU)
One multi-task head: output 0 = misconfigured or not, outputs 1-11 = which vulnerability.
""")
code("!python -m cloudguard.train_encoder --task iam --epochs 8 --batch-size 16")
code('need("results/iam_codebert.json")')

md("""
## 6. Fine-tune CodeBERT on Terraform (GPU)
Predicts which scanner rule IDs a Terraform file violates. `TF_TRAIN_ROWS` caps the
training set so the run fits a free Colab session.
""")
code("""
TF_TRAIN_ROWS = 20000
!python -m cloudguard.train_encoder --task terraform --max-train {TF_TRAIN_ROWS} --epochs 3 --batch-size 16
""")
code('need("results/tf_codebert.json")')

md("""
## 7. Generative model: LoRA fine-tuning (GPU)
A small instruction LLM reads the policy and **generates** the audit as JSON.
The same test policies are scored with the untouched model (zero-shot) and after
LoRA fine-tuning, so the gain from fine-tuning is measured directly.

You may see lines like `memory allocation failed with OOM` while it trains. They are warnings
from the GPU memory allocator, which retries; training continues. Only a red traceback means
a real failure.
""")
code("""
LLM = "Qwen/Qwen2.5-Coder-1.5B-Instruct"      # faster: "Qwen/Qwen2.5-Coder-0.5B-Instruct"
!python -m cloudguard.train_lora --model {LLM} --epochs 3 --batch-size 2 --accum 4
""")
code('need("results/iam_llm_zeroshot.json", "results/iam_llm_lora.json")')

md("## 8. Results")
code("""
import json, glob
import pandas as pd

rows = []
for path in sorted(glob.glob("results/*.json")):
    r = json.load(open(path))
    if "binary" not in r:
        continue
    b = r["binary"]["test"]
    rows.append({
        "task": r["task"], "system": r["system"], "family": r["family"],
        "macro_f1": b["macro_f1"], "precision": b["precision"], "recall": b["recall"],
        "pr_auc": b.get("pr_auc"),
        "tags_macro_f1": r["multilabel"]["test"]["macro_f1"],
        "challenge_macro_f1": r["binary"].get("ood", {}).get("macro_f1"),
    })
table = pd.DataFrame(rows).sort_values(["task", "macro_f1"], ascending=[True, False])
table.round(3)
""")
code("""
import matplotlib.pyplot as plt

colors = {"rules": "#2a78d6", "classical": "#eb6834", "neural": "#1baf7a",
          "generative": "#eda100", "hybrid": "#e87ba4"}
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, task in zip(axes, ["iam", "terraform"]):
    d = table[table.task == task].sort_values("macro_f1")
    ax.barh(d.system, d.macro_f1, color=[colors[f] for f in d.family], height=0.6)
    for y, v in enumerate(d.macro_f1):
        ax.text(v + 0.01, y, f"{v:.3f}", va="center")
    ax.set_xlim(0, 1.12); ax.set_xlabel("macro-F1 on the test set"); ax.set_title(task)
    ax.spines[["top", "right"]].set_visible(False)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
fig.legend(handles, colors.keys(), loc="lower center", ncol=5, frameon=False)
plt.tight_layout(rect=(0, 0.06, 1, 1)); plt.show()
""")
code("""
import os
if not (os.path.exists("results/iam_llm_zeroshot.json") and os.path.exists("results/iam_llm_lora.json")):
    print("LoRA results are missing: step 7 did not finish. Re-run step 7 and read its last error.")
else:
    zs, lora = (json.load(open(f"results/iam_llm_{k}.json")) for k in ("zeroshot", "lora"))
    print("Generative LLM, before -> after LoRA")
    for k in ("macro_f1", "precision", "recall"):
        print(f"  {k:10s} {zs['binary']['test'][k]:.3f} -> {lora['binary']['test'][k]:.3f}")
    print("  valid JSON", f"{zs['meta']['valid_json_rate']:.0%} -> {lora['meta']['valid_json_rate']:.0%}")
    display(pd.DataFrame(lora["meta"]["examples"])[["truth", "generated"]].head(8))
""")

md("""
## 9. Download
- `cloudguard_results.zip` - all metrics plus the small models. **This is the one the GUI needs.**
- `cloudguard_codebert_iam.zip` (about 450 MB, optional) - lets the GUI run CodeBERT live on IAM policies.
- The Terraform CodeBERT model and the LoRA adapter stay in `artifacts/` here; download
  them from the file browser on the left if you want them.

On your PC: `python scripts/import_colab_results.py path/to/cloudguard_results.zip`
""")
code("""
import shutil, os
!zip -qr cloudguard_results.zip results artifacts/iam/xgboost artifacts/iam/tfidf_lr artifacts/terraform/tfidf_lr artifacts/terraform/labels.json data/processed
!zip -qr cloudguard_codebert_iam.zip artifacts/iam/codebert
for f in ("cloudguard_results.zip", "cloudguard_codebert_iam.zip"):
    print(f, f"{os.path.getsize(f) / 1e6:.1f} MB")
from google.colab import files
files.download("cloudguard_results.zip")
""")
code("""
# optional: run this cell to also download the IAM CodeBERT model for live use in the GUI
# files.download("cloudguard_codebert_iam.zip")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU",
    "colab": {"provenance": [], "gpuType": "T4"},
    "kernelspec": {"display_name": "Python 3", "name": "python3"},
    "language_info": {"name": "python"},
})
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
