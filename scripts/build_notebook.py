"""Generate notebooks/CloudGuard_Colab_Training.ipynb (v2).  Run once; the notebook is committed."""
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
# CloudGuard AI - GPU training notebook (v2)

Detect risky AWS IAM policies and Terraform configurations with ML, and compare the models
against security rules.  This run trains on **real GitHub data** as well as the synthetic set,
with **3 seeds**, **windowed Terraform training** and a **rare-flaw boost**.

**Before you start:** `Runtime > Change runtime type > T4 GPU`, then `Runtime > Run all`.
The one manual step is uploading `cloudguard_colab.zip` when cell 3 asks for it
(create it on your PC with `python scripts/make_colab_bundle.py`).

| Step | What runs | Rough time on a T4 (**unmeasured estimates**) |
|---|---|---|
| 4 | Download data, build the real-IAM dataset | 3-5 min |
| 5 | Smoke test of every trainer on ~64 rows (finds GPU problems early) | 6-8 min |
| 6 | Rules + XGBoost + TF-IDF, synthetic and real (CPU) | 15 min |
| 7 | CodeBERT on synthetic IAM (3 seeds, plain and rare-flaw boost) and on **real** IAM (3 seeds) | 25 min |
| 8 | Qwen2.5-Coder LoRA on synthetic and **real** IAM (3 seeds, plus boosted variant) | 2 hours |
| 9 | CodeBERT on Terraform with 4 windows per file (last: the longest step) | 45-60 min |
| 10-11 | Results table, plots, download | 2 min |

Total: about **3.5-4 hours** with 3 seeds (about 1.5 hours with `SEEDS = [0]`).

Steps run in order of importance: if a free-tier quota ends the session during the long
Terraform step, everything else is already finished and saved.

**If the session disconnects:** every finished step is skipped on the next run, and finished
seeds inside a step are skipped too. Set `USE_DRIVE = True` below so results survive a
disconnect (it asks you to allow Google Drive access once).

A failing step now **stops the notebook** with a red message. If that happens, take a
screenshot of the red error *and* of the lines above it, and send both.
""")

md("## 1. Check the GPU")
code("""
import torch
print("torch", torch.__version__, "| GPU available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > T4 GPU"
print(torch.cuda.get_device_name(0))
""")

md("## 2. Settings")
code("""
SEEDS = [0, 1, 2]            # use [0] for a ~1.5 hour run
RUN_BOOST = True             # steps 6 and 9: also train with the rare-flaw boost
RUN_TERRAFORM = True         # step 8 (the longest step)
USE_DRIVE = True             # keep results on Google Drive so a disconnect loses nothing
LLM = "Qwen/Qwen2.5-Coder-1.5B-Instruct"     # faster: "Qwen/Qwen2.5-Coder-0.5B-Instruct"
TF_TRAIN_ROWS = 20000
FORCE = []                   # e.g. ["LoRA real"]: redo a step even if its result exists (after a fix)
seeds = " ".join(map(str, SEEDS))
""")

md("## 3. Upload the project code\nPick `cloudguard_colab.zip` in the file dialog.")
code("""
import os, shutil, zipfile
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
from cloudguard import colab
from cloudguard.colab import step, link_drive
colab.FORCE = FORCE
if USE_DRIVE:
    link_drive()
""")

md("""
## 4. Data
- **AWS IAM Policy Configuration Profiles** (synthetic) - Mendeley Data, DOI 10.17632/3pddspdv4v.1
- **IaC Violation Detection** (real Terraform from GitHub) - github.com/ManassehV2/IaC_Violation_Detection
- **Real IAM policies** are harvested from those Terraform files and labelled by the scanner's
  wildcard rule (tfsec AVD-AWS-0057). The split is grouped by policy shape, so near-identical
  copies never straddle train and test.
""")
code("""
step("download datasets", "python -m cloudguard.download --tf-train",
     ["data/raw/mendeley_iam/02_iam_dataset.csv", "data/raw/iac_violation/aws_train.csv"])
step("build the real IAM dataset", "python -m cloudguard.real_iam",
     ["data/processed/real_iam.json", "results/iamreal_dataset_stats.json"])
import json
st = json.load(open("results/iamreal_dataset_stats.json"))
print({k: st[k] for k in ("unique_policies", "positives", "splits", "splits_sha1")})
""")

md("""
## 5. Smoke test (about 6-8 minutes)
Runs every trainer for one epoch on about 64 rows, including the **longest Terraform files** (the
worst case for GPU memory), the real-data LoRA prompts, and the per-seed resume. Results use a
`smoke_` prefix and are deleted afterwards. If anything fails here, it would have failed hours later.
""")
code("""
cb = "python -m cloudguard.train_encoder --limit 64 --epochs 1 --tag smoke"
step("smoke: CodeBERT synthetic IAM", f"{cb} --task iam --seeds 0 1", ["results/iam_smoke_smoke.json"], force=True)
step("smoke: resume skips finished seeds", f"{cb} --task iam --seeds 0 1 2", ["results/iam_smoke_smoke.json"], force=True)
step("smoke: CodeBERT real IAM", f"{cb} --task iam --dataset real --seeds 0", ["results/iamreal_smoke_smoke.json"], force=True)
step("smoke: CodeBERT Terraform windows, longest files",
     f"{cb} --task terraform --windows 4 --batch-size 16 --max-train 5000 --seeds 0", ["results/tf_smoke_smoke.json"], force=True)
step("smoke: LoRA synthetic IAM", f"python -m cloudguard.train_lora --model {LLM} --limit 16 --epochs 1 --seeds 0",
     ["results/smoke_iam_llm_lora.json"], force=True)
step("smoke: LoRA real IAM", f"python -m cloudguard.train_lora --model {LLM} --dataset real --limit 16 --epochs 1 --seeds 0",
     ["results/smoke_iamreal_llm_lora.json"], force=True)
import glob
for f in glob.glob("results/*smoke*.json") + glob.glob("results/seeds/*smoke*.json"):
    os.remove(f)
print("smoke test passed; smoke results deleted")
""")

md("## 6. Security rules and classical ML (CPU)")
code("""
step("classical ML, synthetic IAM + Terraform",
     "python -m cloudguard.train_classical --task all --max-train 40000",
     ["results/iam_xgboost.json", "results/tf_tfidf_lr.json"])
step("classical ML, real IAM", "python -m cloudguard.train_real", ["results/iamreal_xgboost.json"])
""")

md("""
## 7. CodeBERT on IAM policies (3 seeds)
One multi-task head: verdict plus which flaw. The *boost* variant repeats policies with a rare flaw.
""")
code("""
step("CodeBERT IAM", f"python -m cloudguard.train_encoder --task iam --epochs 8 --seeds {seeds}",
     ["results/iam_codebert.json"])
step("CodeBERT real IAM", f"python -m cloudguard.train_encoder --task iam --dataset real --epochs 8 --seeds {seeds}",
     ["results/iamreal_codebert.json"])
if RUN_BOOST:
    step("CodeBERT IAM + rare-flaw boost",
         f"python -m cloudguard.train_encoder --task iam --epochs 8 --rare-boost 3 --tag codebert_boost --seeds {seeds}",
         ["results/iam_codebert_boost.json"])
""")

md("""
## 8. Generative model: LoRA fine-tuning (synthetic and real IAM)
A small instruction LLM reads the policy and **generates** the audit as JSON. The untouched
model (zero-shot) is scored once in the same pass, so the gain from fine-tuning is measured
directly. You may see `memory allocation failed with OOM` lines: they are allocator warnings
and training continues. Only a red traceback is a real failure.
""")
code("""
step("LoRA synthetic IAM (+ zero-shot)",
     f"python -m cloudguard.train_lora --model {LLM} --seeds {seeds}",
     ["results/iam_llm_zeroshot.json", "results/iam_llm_lora.json"])
step("LoRA real IAM (+ zero-shot)",
     f"python -m cloudguard.train_lora --dataset real --model {LLM} --seeds {seeds}",
     ["results/iamreal_llm_zeroshot.json", "results/iamreal_llm_lora.json"])
if RUN_BOOST:
    step("LoRA synthetic IAM + rare-flaw boost",
         f"python -m cloudguard.train_lora --model {LLM} --rare-boost 3 --tag llm_lora_boost --skip-zero-shot --seeds {seeds}",
         ["results/iam_llm_lora_boost.json"])
""")

md("""
## 9. CodeBERT on Terraform with windows (last, the longest step)
Files longer than 512 tokens (44% of the test set) are cut into overlapping windows; a file's
score is the maximum over its windows. The earlier run truncated them.
""")
code("""
if RUN_TERRAFORM:
    step("CodeBERT Terraform (windows)",
         f"python -m cloudguard.train_encoder --task terraform --windows 4 --max-train {TF_TRAIN_ROWS} --epochs 3 --tag codebert_win --seeds {SEEDS[0]}",
         ["results/tf_codebert_win.json"])
""")

md("## 10. Results")
code("""
import glob, json
import pandas as pd

rows = []
for path in sorted(glob.glob("results/*.json")):
    r = json.load(open(path))
    if "binary" not in r:
        continue
    b = r["binary"]["test"]
    rows.append({
        "task": r["task"], "system": r["system"], "family": r["family"],
        "macro_f1": b["macro_f1"], "std": b.get("macro_f1_std"), "seeds": r["meta"].get("n_seeds", 1),
        "precision": b["precision"], "recall": b["recall"], "pr_auc": b.get("pr_auc"),
        "tags_macro_f1": r.get("multilabel", {}).get("test", {}).get("macro_f1"),
    })
table = pd.DataFrame(rows).sort_values(["task", "macro_f1"], ascending=[True, False])
table.round(3)
""")
code("""
import matplotlib.pyplot as plt

colors = {"rules": "#2a78d6", "classical": "#eb6834", "neural": "#1baf7a",
          "generative": "#eda100", "hybrid": "#e87ba4"}
tasks = [t for t in ("iam", "iam_real", "terraform") if (table.task == t).any()]
fig, axes = plt.subplots(1, len(tasks), figsize=(6.5 * len(tasks), 5.5))
axes = [axes] if len(tasks) == 1 else axes
for ax, task in zip(axes, tasks):
    d = table[table.task == task].sort_values("macro_f1")
    ax.barh(d.system, d.macro_f1, xerr=d["std"].fillna(0), color=[colors[f] for f in d.family], height=0.6)
    for y, v in enumerate(d.macro_f1):
        ax.text(v + 0.012, y, f"{v:.3f}", va="center")
    ax.set_xlim(0, 1.12); ax.set_xlabel("macro-F1 (mean over seeds, bar = std)"); ax.set_title(task)
    ax.spines[["top", "right"]].set_visible(False)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
fig.legend(handles, colors.keys(), loc="lower center", ncol=5, frameon=False)
plt.tight_layout(rect=(0, 0.05, 1, 1)); plt.show()
""")
code("""
import os
for key in ("iam", "iamreal"):
    zp, lp = f"results/{key}_llm_zeroshot.json", f"results/{key}_llm_lora.json"
    if not (os.path.exists(zp) and os.path.exists(lp)):
        print(key, ": LoRA results missing")
        continue
    zs, lora = json.load(open(zp)), json.load(open(lp))
    print(f"[{key}] generative LLM, before -> after LoRA ({lora['meta'].get('n_seeds', 1)} seed(s))")
    for k in ("macro_f1", "precision", "recall"):
        print(f"  {k:10s} {zs['binary']['test'][k]:.3f} -> {lora['binary']['test'][k]:.3f}")
""")

md("""
## 11. Download
- `cloudguard_results.zip` - all metrics and the small models. **This is the one the GUI needs.**

On your PC: `python scripts/import_colab_results.py path/to/cloudguard_results.zip`
""")
code("""
import os
!zip -qr cloudguard_results.zip results artifacts/iam/xgboost artifacts/iam/tfidf_lr artifacts/iam_real artifacts/terraform/tfidf_lr artifacts/terraform/labels.json
print("cloudguard_results.zip", f"{os.path.getsize('cloudguard_results.zip') / 1e6:.1f} MB")
from google.colab import files
files.download("cloudguard_results.zip")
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
