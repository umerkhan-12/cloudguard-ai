"""Build the project proposal and final report (docs/*.docx) and their figures from results/.

    python scripts/build_docs.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DOCS = ROOT / "docs"
FIG = DOCS / "figures"
REPO = "https://github.com/umerkhan-12/cloudguard-ai"
APP = "https://cloudguardai.streamlit.app"

# Fill these in before submitting (also editable directly in Word).
COURSE = "Generative AI"
INSTRUCTOR = "Dr. Usman Ali"
INSTITUTION = ("FAST National University of Computer and Emerging Sciences (FAST-NUCES)\n"
               "Karachi Campus\n"
               "Department of Computer Science, BS Computer Science (BSCS)")
MEMBERS = [("Umer Khan", "23K-0798"), ("Ali Bhutto", "23K-0730")]
DATE = "29 November 2026"

FAMILY_COLOR = {"rules": "#2a78d6", "classical": "#eb6834", "neural": "#1baf7a",
                "generative": "#eda100", "hybrid": "#e87ba4"}
ACCENT = RGBColor(0x1F, 0x3A, 0x5F)


def load(name):
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


def f1(r, split="test"):
    return r["binary"][split]["macro_f1"]


# ---------------------------------------------------------------- figures
IAM_SYSTEMS = [("iam_hybrid", "Hybrid (rules + XGBoost)"), ("iam_codebert", "CodeBERT (fine-tuned)"),
               ("iam_llm_lora", "Qwen2.5-Coder + LoRA"), ("iam_xgboost", "XGBoost"),
               ("iam_rules_expert", "Expert rules"), ("iam_tfidf_lr", "TF-IDF + LR"),
               ("iam_rules_naive", "Naive rules"), ("iam_llm_zeroshot", "Qwen2.5-Coder zero-shot")]


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)


def make_figures():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})

    # 1. IAM test vs challenge
    rows = [(lbl, load(k)) for k, lbl in IAM_SYSTEMS]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = range(len(rows))[::-1]
    for yi, (lbl, r) in zip(y, rows):
        ax.barh(yi + 0.18, f1(r), 0.36, color=FAMILY_COLOR[r["family"]])
        ax.barh(yi - 0.18, r["binary"]["ood"]["macro_f1"], 0.36, color=FAMILY_COLOR[r["family"]], alpha=0.45)
        ax.text(f1(r) + 0.01, yi + 0.18, f"{f1(r):.3f}", va="center", fontsize=8)
        ax.text(r["binary"]["ood"]["macro_f1"] + 0.01, yi - 0.18, f"{r['binary']['ood']['macro_f1']:.3f}",
                va="center", fontsize=8, color="#555")
    ax.set_yticks(list(y), [l for l, _ in rows])
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("macro-F1  (solid = test split, light = 40-policy challenge set)")
    ax.set_title("Synthetic IAM policies: is the policy misconfigured?")
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "iam_verdict.png", dpi=200)
    plt.close(fig)

    # 2. Which-flaw (tags) macro-F1
    tag_rows = [(lbl, load(k)) for k, lbl in IAM_SYSTEMS if k not in ("iam_rules_naive",)]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = range(len(tag_rows))[::-1]
    for yi, (lbl, r) in zip(y, tag_rows):
        v = r["multilabel"]["test"]["macro_f1"]
        ax.barh(yi, v, 0.6, color=FAMILY_COLOR[r["family"]])
        ax.text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=8)
    ax.set_yticks(list(y), [l for l, _ in tag_rows])
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("macro-F1 over the 11 vulnerability types (test split)")
    ax.set_title("Explaining the verdict: which flaw is it?")
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "iam_tags.png", dpi=200)
    plt.close(fig)

    # 3. Real IAM
    real = [("iamreal_xgboost", "XGBoost (real)"), ("iamreal_tfidf_lr", "TF-IDF + LR (real)"),
            ("iamreal_rules_expert", "Expert rules"), ("iamreal_transfer_xgboost", "XGBoost (synthetic -> real)"),
            ("iamreal_rules_naive", "Naive rules"), ("iamreal_transfer_tfidf_lr", "TF-IDF + LR (synthetic -> real)")]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    y = range(len(real))[::-1]
    for yi, (k, lbl) in zip(y, real):
        r = load(k)
        lo, hi = r["binary"]["test"]["macro_f1_ci95"]
        v = f1(r)
        ax.barh(yi, v, 0.6, color=FAMILY_COLOR.get(r["family"], "#888"))
        ax.errorbar(v, yi, xerr=[[v - lo], [hi - v]], color="#333", capsize=3, lw=1)
        ax.text(hi + 0.01, yi, f"{v:.3f}", va="center", fontsize=8)
    ax.set_yticks(list(y), [l for _, l in real])
    ax.set_xlim(0.4, 0.95)
    ax.set_xlabel("macro-F1 on 295 real test policies (bars: 95% bootstrap interval)")
    ax.set_title("Real IAM policies harvested from GitHub Terraform")
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "real_iam.png", dpi=200)
    plt.close(fig)

    # 4. Terraform
    tf = [("tf_tfidf_lr", "TF-IDF + LR"), ("tf_codebert", "CodeBERT (fine-tuned)"), ("tf_rules", "Lightweight rules")]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    y = range(len(tf))[::-1]
    for yi, (k, lbl) in zip(y, tf):
        r = load(k)
        a, b = f1(r), r["multilabel"]["test_common_rules"]["micro_f1"]
        ax.barh(yi + 0.18, a, 0.36, color=FAMILY_COLOR[r["family"]])
        ax.barh(yi - 0.18, b, 0.36, color=FAMILY_COLOR[r["family"]], alpha=0.45)
        ax.text(a + 0.01, yi + 0.18, f"{a:.3f}", va="center", fontsize=8)
        ax.text(b + 0.01, yi - 0.18, f"{b:.3f}", va="center", fontsize=8, color="#555")
    ax.set_yticks(list(y), [l for _, l in tf])
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("solid = any violation (macro-F1), light = 25 shared rule IDs (micro-F1)")
    ax.set_title("Terraform files: reproducing the scanner's findings (696 gold files)")
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "terraform.png", dpi=200)
    plt.close(fig)

    # 5. Before / after LoRA
    zs, lo = load("iam_llm_zeroshot"), load("iam_llm_lora")
    keys = [("macro_f1", "Verdict macro-F1"), ("precision", "Precision"), ("recall", "Recall")]
    vals_zs = [zs["binary"]["test"][k] for k, _ in keys] + [zs["multilabel"]["test"]["macro_f1"]]
    vals_lo = [lo["binary"]["test"][k] for k, _ in keys] + [lo["multilabel"]["test"]["macro_f1"]]
    labels = [l for _, l in keys] + ["Which-flaw macro-F1"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = range(len(labels))
    ax.bar([i - 0.2 for i in x], vals_zs, 0.4, color="#bbbbbb", label="zero-shot (no training)")
    ax.bar([i + 0.2 for i in x], vals_lo, 0.4, color=FAMILY_COLOR["generative"], label="after LoRA (7 min on a T4)")
    for i, (a, b) in enumerate(zip(vals_zs, vals_lo)):
        ax.text(i - 0.2, a + 0.02, f"{a:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.2, b + 0.02, f"{b:.2f}", ha="center", fontsize=8)
    ax.set_xticks(list(x), labels)
    ax.set_ylim(0, 1.12)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax.set_title("Qwen2.5-Coder-1.5B-Instruct before and after LoRA fine-tuning")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "lora_before_after.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- docx helpers
def new_doc():
    d = Document()
    sec = d.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Cm(2.3))
    sec.top_margin = sec.bottom_margin = Cm(2.2)
    st = d.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.line_spacing = 1.15
    for lvl, size in ((1, 16), (2, 13), (3, 11.5)):
        h = d.styles[f"Heading {lvl}"]
        h.font.name = "Calibri"
        h.font.size = Pt(size)
        h.font.bold = True
        h.font.color.rgb = ACCENT
        h.paragraph_format.space_before = Pt(14 if lvl == 1 else 10)
        h.paragraph_format.space_after = Pt(6)
        h.paragraph_format.keep_with_next = True
    # page numbers in footer
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _field(p, "PAGE")
    return d


def _field(paragraph, code):
    run = paragraph.add_run()
    for tag, text in (("begin", None), (None, code), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)


def toc(d):
    p = d.add_paragraph()
    _field(p, 'TOC \\o "1-2" \\h \\z \\u')


def para(d, text, bold_lead=None, style=None, italic=False):
    p = d.add_paragraph(style=style)
    if bold_lead:
        p.add_run(bold_lead).bold = True
    r = p.add_run(text)
    r.italic = italic
    return p


def bullets(d, items, numbered=False):
    for it in items:
        p = d.add_paragraph(style="List Number" if numbered else "List Bullet")
        if isinstance(it, tuple):
            p.add_run(it[0]).bold = True
            p.add_run(it[1])
        else:
            p.add_run(it)


def _shade(cell, hex_):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_)
    tcPr.append(shd)


def table(d, header, rows, widths=None, caption=None):
    t = d.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        _shade(c, "1F3A5F")
        c.paragraphs[0].paragraph_format.keep_with_next = True
    for k, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(9.5)
            cells[i].paragraphs[0].paragraph_format.keep_with_next = True
            if k % 2:
                _shade(cells[i], "EEF2F7")
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    if caption:
        cp = d.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cp.add_run(caption)
        r.italic = True
        r.font.size = Pt(9)
    else:
        d.add_paragraph()
    return t


def figure(d, name, caption, width=15.5):
    d.add_picture(str(FIG / name), width=Cm(width))
    d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp = d.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cp.add_run(caption)
    r.italic = True
    r.font.size = Pt(9)


def page_break(d):
    d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def title_page(d, kind):
    for _ in range(3):
        d.add_paragraph()
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(INSTITUTION)
    r.font.size = Pt(13)
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"Course: {COURSE}")
    r.font.size = Pt(12)
    d.add_paragraph()
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("CloudGuard AI")
    r.bold = True
    r.font.size = Pt(30)
    r.font.color.rgb = ACCENT
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Detecting risky AWS IAM policies and Terraform configurations with machine learning\n"
                  "and generative AI, compared against security rules")
    r.font.size = Pt(13)
    d.add_paragraph()
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(kind)
    r.bold = True
    r.font.size = Pt(16)
    d.add_paragraph()
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("Group members").bold = True
    t = d.add_table(rows=1, cols=2)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(("Name", "Roll number")):
        t.rows[0].cells[i].text = ""
        t.rows[0].cells[i].paragraphs[0].add_run(h).bold = True
        _shade(t.rows[0].cells[i], "EEF2F7")
    for name, roll in MEMBERS:
        c = t.add_row().cells
        c[0].text, c[1].text = name, roll
    for row in t.rows:
        row.cells[0].width, row.cells[1].width = Cm(6), Cm(5)
    d.add_paragraph()
    for lead, val in (("Instructor: ", INSTRUCTOR), ("GitHub repository: ", REPO), ("Live demo: ", APP), ("Date: ", DATE)):
        p = d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run(lead).bold = True
        p.add_run(val)
    page_break(d)


# ---------------------------------------------------------------- shared text
REFERENCES = [
    "O. Q. Shubho. AWS IAM Policy Configuration Profiles Dataset for Cloud Misconfiguration Detection. "
    "Mendeley Data, v1, 2026. DOI 10.17632/3pddspdv4v.1 (CC BY 4.0).",
    "ManassehV2. IaC Violation Detection dataset (Terraform files labelled by tfsec and Terrascan). "
    "https://github.com/ManassehV2/IaC_Violation_Detection",
    "Z. Feng et al. CodeBERT: A Pre-Trained Model for Programming and Natural Languages. Findings of EMNLP 2020. arXiv:2002.08155.",
    "E. J. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022. arXiv:2106.09685.",
    "B. Hui et al. Qwen2.5-Coder Technical Report. 2024. arXiv:2409.12186.",
    "T. Chen and C. Guestrin. XGBoost: A Scalable Tree Boosting System. KDD 2016. arXiv:1603.02754.",
    "Aqua Security. tfsec / Trivy rule documentation (Aqua Vulnerability Database). https://avd.aquasec.com",
    "Amazon Web Services. IAM JSON policy reference and security best practices in IAM. https://docs.aws.amazon.com/IAM/",
    "A. Rahman, C. Parnin, L. Williams. The Seven Sins: Security Smells in Infrastructure as Code Scripts. ICSE 2019.",
]


# ---------------------------------------------------------------- proposal
def build_proposal():
    d = new_doc()
    title_page(d, "Project Proposal")

    d.add_heading("1. Background", 1)
    para(d, "Most cloud security incidents are caused by misconfiguration rather than by software bugs: an IAM "
            "policy that grants \"Action\": \"*\", a bucket open to the public, a role that anyone can assume. "
            "Infrastructure-as-code (IaC) tools such as Terraform turn these settings into text files that can be "
            "checked before deployment. Today that checking is done by rule-based scanners (tfsec, Checkov, "
            "Terrascan). Rules are precise but must be written by hand for every pattern, and they do not explain "
            "risk in natural language.")
    d.add_heading("2. Problem statement", 1)
    para(d, "Can machine-learning models, and in particular generative AI models, detect risky AWS IAM policies and "
            "Terraform configurations as well as security rules do, and can they also say which vulnerability is "
            "present? We want a fair, measured answer instead of a demo that only shows the cases that work.")
    d.add_heading("3. Objectives", 1)
    bullets(d, [
        "Build a rule engine for AWS IAM policies (expert checks with fix advice) and a naive wildcard baseline.",
        "Train classical ML detectors (XGBoost on engineered policy features; TF-IDF + logistic regression).",
        "Fine-tune a code encoder (CodeBERT) to predict the verdict and the vulnerability types.",
        "Fine-tune a generative code LLM (Qwen2.5-Coder) with LoRA to write the audit as JSON, and compare it "
        "with the same model used zero-shot.",
        "Apply the same approach to Terraform files labelled by real scanners.",
        "Evaluate every detector on the same test data with the same metrics, including data it was not trained on.",
        "Build a GUI that scans a policy or Terraform file live and presents the results for the demo.",
    ])
    d.add_heading("4. Datasets", 1)
    table(d, ["Dataset", "Content", "Use"], [
        ["AWS IAM Policy Configuration Profiles (Mendeley Data, DOI 10.17632/3pddspdv4v.1)",
         "1,000 IAM policies, 300 misconfigured, 11 vulnerability labels", "Main IAM benchmark"],
        ["IaC Violation Detection (ManassehV2, GitHub)",
         "Real Terraform files from GitHub labelled with tfsec / Terrascan rule IDs (train, eval, gold)",
         "Terraform benchmark; source of real IAM policies"],
        ["Hand-written challenge set", "40 IAM policies in styles the training data does not use",
         "Generalisation test"],
    ], widths=[5.5, 6.5, 4])
    d.add_heading("5. Proposed methodology", 1)
    bullets(d, [
        ("Rules. ", "11 expert IAM checks (full admin, wildcard action/resource, PassRole, public principal, "
                    "missing MFA, missing encryption, ...) and about 36 Terraform checks mapped to tfsec IDs."),
        ("Classical ML. ", "XGBoost on about 40 engineered features; TF-IDF n-grams with logistic regression."),
        ("Fine-tuned encoder. ", "CodeBERT with a multi-task head: one output for the verdict and one per vulnerability."),
        ("Generative LLM. ", "Qwen2.5-Coder-1.5B-Instruct with LoRA adapters (about 0.3% of the parameters "
                             "trained) on a Google Colab T4 GPU; output is a JSON audit."),
        ("Hybrid. ", "Flag a policy if either the rules or XGBoost flag it."),
        ("Evaluation. ", "Precision, recall, macro-F1, PR-AUC, bootstrap confidence intervals, 5-fold "
                         "cross-validation, a duplicate-safe split and a check for label leakage."),
    ])
    d.add_heading("6. Tools", 1)
    para(d, "Python, scikit-learn, XGBoost, PyTorch, Hugging Face Transformers and PEFT, Google Colab (T4 GPU), "
            "Streamlit and Altair for the GUI, Git and GitHub.")
    d.add_heading("7. Expected outcomes", 1)
    bullets(d, [
        "A comparison table of rules, classical ML, a fine-tuned encoder and a fine-tuned generative LLM.",
        "A measurement of how much LoRA fine-tuning improves a small LLM over zero-shot use.",
        "An honest account of where models fail (unseen policy styles, rare vulnerabilities, label leakage).",
        "A working GUI and a public, reproducible GitHub repository.",
    ])
    d.add_heading("8. Plan", 1)
    table(d, ["Week", "Work"], [
        ["1", "Datasets, cleaning, splits, rule engine"],
        ["2", "Classical models, evaluation code, Terraform pipeline"],
        ["3", "CodeBERT and LoRA fine-tuning on Colab"],
        ["4", "GUI, extra evaluation (challenge set, real data), report and presentation"],
    ], widths=[2, 14])
    d.add_heading("9. Division of work", 1)
    table(d, ["Member", "Responsibility"], [
        ["Umer Khan", "Design, datasets, rule engine, classical models, evaluation, GUI, report"],
        ["Ali Bhutto", "GPU training runs on Google Colab (CodeBERT, LoRA), result collection and checking"],
    ], widths=[4, 12])
    d.add_heading("References", 1)
    bullets(d, REFERENCES, numbered=True)
    out = DOCS / "CloudGuard_AI_Project_Proposal.docx"
    d.save(out)
    return out


# ---------------------------------------------------------------- report
def build_report():
    d = new_doc()
    title_page(d, "Final Project Report")

    cp = d.add_paragraph()
    r = cp.add_run("Contents")
    r.bold, r.font.size, r.font.color.rgb = True, Pt(16), ACCENT
    toc(d)
    page_break(d)

    stats = load("iam_dataset_stats")
    real_stats = load("iamreal_dataset_stats")
    zs, lora, cb, hy = load("iam_llm_zeroshot"), load("iam_llm_lora"), load("iam_codebert"), load("iam_hybrid")
    leak = load("iam_leakage")
    tfcb = load("tf_codebert")

    d.add_heading("Abstract", 1)
    para(d, "CloudGuard AI detects risky AWS IAM policies and Terraform configurations and compares four kinds of "
            "detector on the same data: hand-written security rules, classical machine learning (XGBoost, TF-IDF "
            "with logistic regression), a fine-tuned code encoder (CodeBERT) and a generative code LLM "
            "(Qwen2.5-Coder-1.5B-Instruct) fine-tuned with LoRA to write its audit as JSON. "
            f"On the synthetic IAM benchmark the best systems reach a macro-F1 of {f1(hy):.3f}; LoRA fine-tuning "
            f"lifts the LLM from {f1(zs):.3f} (zero-shot) to {f1(lora):.3f} after about seven minutes on a T4 GPU. "
            "The fine-tuned neural models judge well but explain worse: their per-vulnerability scores are below "
            "XGBoost and the rules. On 40 policies written in unseen styles, the expert rules generalise best "
            f"({f1(load('iam_rules_expert'), 'ood'):.3f}). We also built a real-data benchmark of "
            f"{real_stats['unique_policies']:,} IAM policies harvested from GitHub Terraform files; there all "
            "scores drop to 0.63-0.78 and learned models are only slightly better than rules. A Streamlit GUI "
            "scans policies and Terraform files live and presents every result.")

    d.add_heading("1. Introduction", 1)
    para(d, "Misconfigured identity and access management (IAM) is one of the most common causes of cloud breaches. "
            "An AWS IAM policy is a JSON document that says which principal may perform which actions on which "
            "resources under which conditions. One wildcard in the wrong place, a missing MFA condition, or "
            "iam:PassRole on every role can give an attacker full control of an account. With infrastructure as "
            "code (Terraform), these policies live in text files and can be checked before deployment.")
    para(d, "Rule-based scanners are the industry standard for that check. This project asks whether machine "
            "learning and generative AI can do the same job, how they compare when measured fairly, and where they "
            "fail. The generative-AI part is a code LLM that is fine-tuned with LoRA to read a policy and generate "
            "a structured audit: a verdict and the list of vulnerabilities.")
    d.add_heading("1.1 Objectives", 2)
    bullets(d, [
        "Build security rules for IAM (11 checks) and Terraform (36 checks) as the baseline.",
        "Train classical ML, a fine-tuned encoder and a LoRA-tuned generative LLM on the same data.",
        "Measure all of them with the same test rows and the same metric code, including data in unseen styles "
        "and real policies.",
        "Present the work in an interactive GUI.",
    ])

    d.add_heading("2. Related work", 1)
    para(d, "Rule-based IaC scanners such as tfsec/Trivy, Checkov and Terrascan encode best practices as checks; "
            "Rahman et al. catalogued common security smells in IaC scripts. CodeBERT (Feng et al., 2020) is a "
            "transformer pre-trained on code and natural language and is a standard baseline for code "
            "classification. LoRA (Hu et al., 2022) fine-tunes large language models by training small low-rank "
            "adapter matrices while the base weights stay frozen, which makes fine-tuning a 1.5-billion-parameter "
            "model possible on a free Colab GPU. Qwen2.5-Coder (Hui et al., 2024) is an open code LLM family. "
            "XGBoost (Chen and Guestrin, 2016) is a strong tabular learner for engineered features. The datasets "
            "come from the Mendeley IAM dataset (Shubho, 2026) and the IaC Violation Detection dataset.")

    d.add_heading("3. Datasets", 1)
    d.add_heading("3.1 Synthetic IAM policies (Mendeley Data)", 2)
    sp = stats["splits"]
    para(d, f"{stats['n_records']:,} AWS IAM policies, {stats['n_misconfigured']} of them misconfigured, each "
            "labelled with up to 11 vulnerability types (full admin, wildcard action, wildcard resource, "
            "NotAction allow, PassRole wildcard, privilege escalation, public principal, cross-account access "
            "without ExternalId, missing MFA on privileged operations, missing encryption, removed guardrail "
            f"conditions). Split: {sp['train']['n']} train / {sp['val']['n']} validation / {sp['test']['n']} test, duplicate-safe "
            "(identical policies never straddle train and test).")
    d.add_heading("3.2 Terraform files (IaC Violation Detection)", 2)
    para(d, "Real Terraform files collected from GitHub and labelled with the rule IDs reported by tfsec and "
            "Terrascan. We use the published train split (sampled to 40,000 files for TF-IDF and 20,000 for "
            "CodeBERT), the eval split for validation and the gold split (696 unique files) for testing. Training "
            "files that also occur in the gold set are removed.")
    d.add_heading("3.3 Real IAM policies (built in this project)", 2)
    para(d, "To test on real rather than synthetic policies, we searched 47,391 real Terraform files for IAM "
            "policies written as JSON heredocs, jsonencode(...) or aws_iam_policy_document blocks, and parsed "
            "6,779 of them. The label is the scanner's verdict for the wildcard rule (tfsec/Trivy AVD-AWS-0057), "
            "kept only where it can be attributed to a single policy: in a file without findings every policy is "
            "negative; in a flagged file a policy is positive only if it is the file's only policy. After removing "
            "duplicates and conflicting copies: 1,970 unique policies, 1,142 flagged, split 1,380 / 295 / 295 and "
            "grouped by policy shape so near-identical copies never straddle train and test.")
    d.add_heading("3.4 Challenge set", 2)
    para(d, "40 hand-written IAM policies (20 safe, 20 risky) in styles the generator never uses, written after the "
            "rule engine was frozen. It measures generalisation beyond the training distribution.")

    d.add_heading("4. Methodology", 1)
    d.add_heading("4.1 Security rules", 2)
    para(d, "Eleven expert IAM checks, one per vulnerability type, each with a severity and fix advice. They "
            "understand that a Deny statement with a wildcard is harmless and that conditions can scope a wildcard. "
            "A naive baseline flags any wildcard. For Terraform, 36 lightweight text checks are mapped to tfsec IDs.")
    d.add_heading("4.2 Classical machine learning", 2)
    para(d, "XGBoost on 39 engineered features (counts of wildcards, risky actions, conditions, principals, "
            "encryption and MFA keys, and so on; 15 extra wildcard-position features for real policies) and a "
            "TF-IDF n-gram model with logistic regression on the normalised policy text. One binary model gives "
            "the verdict, and one model per vulnerability type gives the tags. Thresholds are tuned on validation data.")
    d.add_heading("4.3 Fine-tuned encoder: CodeBERT", 2)
    para(d, "microsoft/codebert-base with a 12-output multi-task head (output 0: misconfigured or not, outputs "
            "1-11: which vulnerability), trained with binary cross-entropy and mixed precision for 8 epochs "
            f"(IAM, {cb['meta']['train_seconds']/60:.1f} min) and 3 epochs on 20,000 Terraform files "
            f"({tfcb['meta']['train_seconds']/60:.0f} min) on a Tesla T4.")
    d.add_heading("4.4 Generative LLM: Qwen2.5-Coder + LoRA", 2)
    para(d, "Qwen2.5-Coder-1.5B-Instruct receives an instruction and the policy and must generate a JSON answer "
            "such as {\"verdict\": \"misconfigured\", \"vulnerabilities\": [\"passrole_wildcard\"]}. LoRA adapters "
            f"(rank 16, alpha 32, on the attention projections) train {lora['meta']['trainable_params']/1e6:.2f}M of "
            f"{lora['meta']['total_params']/1e6:,.0f}M parameters (0.28%) for 3 epochs "
            f"({lora['meta']['train_seconds']/60:.1f} min on a T4). The same model without training is scored on the "
            "same test policies as the zero-shot baseline, so the effect of fine-tuning is measured directly.")
    d.add_heading("4.5 Hybrid", 2)
    para(d, "A policy is flagged if the expert rules or XGBoost flag it; the tags are the union of both.")
    d.add_heading("4.6 Keeping the comparison fair", 2)
    nl = leak["names_only_model"]["macro_f1"]
    bullets(d, [
        ("Label leakage removed. ", f"{stats['positives_with_revealing_sid']} of {stats['n_misconfigured']} "
         "misconfigured policies contain a statement named after its flaw (AdminAccess, PassAnyRole, ...). A model "
         f"that only sees these names scores {nl:.3f}. All models are trained and tested with statement names "
         "removed and statement order normalised."),
        ("Same test rows and metric code ", "for every system (cloudguard/report.py)."),
        ("Validation-only tuning, ", "bootstrap 95% confidence intervals and 5-fold cross-validation."),
        ("Grouped splits ", "(duplicates for synthetic IAM, policy shape for real IAM)."),
    ])

    d.add_heading("5. Experimental setup", 1)
    para(d, "Classical models were trained on CPU. The GPU models were trained on Google Colab with a Tesla T4 "
            "(PyTorch, Transformers 5.22, PEFT 0.21), seed 42, one run each; the full executed notebook is in the "
            "repository (notebooks/CloudGuard_Colab_Training_final_run.ipynb). Metrics: precision, recall, "
            "macro-F1 of the binary verdict (the main metric, robust to class imbalance), macro-F1 over the "
            "vulnerability types, PR-AUC for scored models, and 95% bootstrap intervals.")

    d.add_heading("6. Results", 1)
    d.add_heading("6.1 Synthetic IAM: verdict", 2)
    rows = []
    for k, lbl in IAM_SYSTEMS:
        r = load(k)
        b = r["binary"]["test"]
        lo, hi = b["macro_f1_ci95"]
        rows.append([lbl, f"{b['macro_f1']:.3f} ({lo:.2f}-{hi:.2f})", f"{b['precision']:.2f}", f"{b['recall']:.2f}",
                     "-" if k == "iam_rules_naive" else f"{r['multilabel']['test']['macro_f1']:.3f}",
                     f"{r['binary']['ood']['macro_f1']:.3f}"])
    table(d, ["System", "Macro-F1 (95% CI)", "Precision", "Recall", "Which flaw", "Challenge"], rows,
          widths=[4.6, 3.4, 1.9, 1.7, 2.1, 2.1],
          caption=f"Table 1. Test split: {sp['test']['n']} policies, 45 misconfigured. 'Which flaw' = macro-F1 over the 11 "
                  "vulnerability types. 'Challenge' = 40 policies in unseen styles.")
    figure(d, "iam_verdict.png", "Figure 1. Verdict macro-F1 on the test split and on the challenge set.")
    para(d, "Hybrid, CodeBERT and the LoRA LLM tie at 0.992 with no false alarms and one missed policy each; "
            "XGBoost and the expert rules reach 0.984. The confidence intervals overlap completely, so there is no "
            "clear winner on this split. 5-fold cross-validation (cheap models only) gives the hybrid 0.986, "
            "XGBoost 0.985, expert rules 0.965, TF-IDF 0.959 and naive rules 0.670.")

    d.add_heading("6.2 Synthetic IAM: which vulnerability", 2)
    figure(d, "iam_tags.png", "Figure 2. Macro-F1 over the 11 vulnerability types.")
    para(d, f"The neural models explain worse than they judge: CodeBERT {cb['multilabel']['test']['macro_f1']:.3f} "
            f"and LoRA {lora['multilabel']['test']['macro_f1']:.3f}, against XGBoost 0.937 and the hybrid 0.930. "
            "The hardest types are 'no MFA on privileged operations' (XGBoost 1.00, rules 0.40, LoRA 0.36, "
            "CodeBERT 0.22) and 'guardrail conditions removed' (0.40-0.46 for rules and classical models, "
            "0.10 CodeBERT, 0.00 LoRA). These are rare in the training data and depend on the absence of something.")

    d.add_heading("6.3 Generative LLM: zero-shot vs LoRA", 2)
    figure(d, "lora_before_after.png", "Figure 3. The same LLM before and after LoRA fine-tuning.")
    para(d, f"Out of the box the model answers 'misconfigured' with all 11 vulnerability tags for almost every "
            f"policy (precision {zs['binary']['test']['precision']:.2f}, recall 1.00, macro-F1 {f1(zs):.3f}). "
            f"After LoRA fine-tuning it reaches {f1(lora):.3f} with {lora['meta']['valid_json_rate']:.0%} valid "
            "JSON answers, and it is the second-best system on the challenge set (0.850). Fine-tuning, not "
            "prompting, made the generative model useful for this task.")

    d.add_heading("6.4 Generalisation to unseen styles", 2)
    para(d, "On the 40-policy challenge set the expert rules score 0.900, LoRA 0.850, the hybrid 0.848, XGBoost "
            "0.825, CodeBERT 0.771 (7 false alarms among 20 safe policies) and TF-IDF 0.744. The learned models "
            "partly memorised the generator's templates; the rules encode the security idea itself.")

    d.add_heading("6.5 Real IAM policies", 2)
    real_rows = []
    for k, lbl in [("iamreal_xgboost", "XGBoost trained on real"), ("iamreal_tfidf_lr", "TF-IDF + LR trained on real"),
                   ("iamreal_rules_expert", "Expert rules (wildcard checks)"),
                   ("iamreal_transfer_xgboost", "XGBoost trained on synthetic"),
                   ("iamreal_rules_naive", "Naive rules"), ("iamreal_transfer_tfidf_lr", "TF-IDF + LR trained on synthetic")]:
        b = load(k)["binary"]["test"]
        lo, hi = b["macro_f1_ci95"]
        real_rows.append([lbl, f"{b['macro_f1']:.3f} ({lo:.2f}-{hi:.2f})", f"{b['precision']:.2f}", f"{b['recall']:.2f}"])
    table(d, ["System", "Macro-F1 (95% CI)", "Precision", "Recall"], real_rows, widths=[6.5, 4, 2.5, 2.5],
          caption="Table 2. Real IAM test split: 295 policies, 171 flagged by the scanner.")
    figure(d, "real_iam.png", "Figure 4. Real policies: learned models are only slightly better than rules.")
    para(d, "Real data is much harder (0.63-0.78 instead of 0.95-0.99). The label is a scanner's verdict with "
            "exceptions (for example, wildcards on actions that cannot be scoped are tolerated), it can depend on "
            "whether the scanner resolved Terraform references, and file-level labels cannot always be attributed "
            "to one policy. Trained on real policies, XGBoost (0.775) and TF-IDF (0.766) beat the expert rules "
            "(0.753) slightly; cross-validation shows the same order (0.763, 0.753, 0.726). XGBoost trained only on "
            "synthetic policies transfers reasonably (0.750), the synthetic TF-IDF model does not (0.634). "
            "Caveat: the 15 extra XGBoost features were designed after inspecting disagreements that included test "
            "policies, so its score is somewhat optimistic.")

    d.add_heading("6.6 Terraform", 2)
    tf_rows = []
    for k, lbl, data in [("tf_tfidf_lr", "TF-IDF + LR", "40,000 files"), ("tf_codebert", "CodeBERT (fine-tuned)", "20,000 files, 3 epochs"),
                         ("tf_rules", "Lightweight rules (36 checks)", "none")]:
        r = load(k)
        b = r["binary"]["test"]
        tf_rows.append([lbl, f"{b['macro_f1']:.3f}", f"{b['precision']:.2f}", f"{b['recall']:.2f}",
                        f"{r['multilabel']['test_common_rules']['micro_f1']:.3f}", data])
    table(d, ["System", "Any violation", "Precision", "Recall", "Shared rules", "Training data"], tf_rows,
          widths=[4.4, 2.3, 1.9, 1.7, 2.3, 3.4],
          caption="Table 3. Terraform gold split (696 files). 'Shared rules' = micro-F1 over the 25 rule IDs every system covers.")
    figure(d, "terraform.png", "Figure 5. Terraform: text model best at 'anything wrong', rules best per rule.")
    para(d, "TF-IDF is best at deciding whether a file has any violation (0.941); the hand-written checks match "
            f"the scanner best per rule (0.948). CodeBERT ({f1(tfcb):.3f}) is held back by its 512-token window: "
            f"{tfcb['meta']['test_files_truncated']:.0%} of the test files are longer and were cut off. Because "
            "the labels come from rule-based scanners, a model can imitate them but cannot be shown to beat them here.")

    d.add_heading("7. The GUI application", 1)
    para(d, f"app/streamlit_app.py is a Streamlit application, deployed on Streamlit Community Cloud at {APP} "
            "(locally: streamlit run app/streamlit_app.py). Pages:")
    bullets(d, [
        ("Overview: ", "a three-step 'try it' guide, the four detector families and headline numbers."),
        ("IAM policy scanner: ", "upload a .json policy file, paste a policy, or pick a test or challenge "
         "sample; every detector's verdict side by side, the rule findings with severity and fix advice, and "
         "the features XGBoost relied on."),
        ("Real IAM scanner: ", "real policies from GitHub with the scanner's verdict and where rules and models disagree."),
        ("Terraform scanner: ", "upload one or several .tf files, paste code, or pick a gold sample; "
         "rule-by-rule findings, ranked by severity, against the scanner's labels."),
        ("Results: ", "headline table, per-vulnerability heatmap, unseen styles, label leakage, Terraform, "
         "fine-tuning before/after, disagreements and the real-data comparison."),
        ("Method and limits: ", "how the evaluation works and what it cannot show."),
    ])
    para(d, "Using the scanners. A user can upload their own file, paste text or choose a sample. The scan "
            "runs as soon as the input arrives, and editing the text re-runs it, so the effect of a change is "
            "visible at once. Each scan shows:")
    bullets(d, [
        ("A plain verdict at the top: ", "green 'Looks safe' when no detector flags the input, red "
         "'Misconfigured' or 'Has violations' when all of them do, and amber when they disagree, with how "
         "many detectors flagged it."),
        ("The first fix: ", "the advice for the most serious finding. IAM findings carry the rule engine's "
         "severity; each Terraform check is given tfsec's default severity (critical, high, medium, low), so "
         "an SSH port open to the internet is listed before missing bucket logging."),
        ("A downloadable report: ", "the full scan (input, every detector's output and the findings) as a "
         "JSON file."),
    ])
    para(d, "Sample files to try (a risky and a safe IAM policy and an insecure Terraform file) are offered "
            "on the upload screen and kept in the repository's examples/ folder. Rules, XGBoost and TF-IDF run "
            "live on uploaded input. CodeBERT and the LoRA model are too large for the repository, so the GUI "
            "shows their recorded predictions on the dataset samples only.")

    d.add_heading("8. Discussion", 1)
    bullets(d, [
        ("Naive rules are not enough; expert rules are strong. ", "Flagging every wildcard produces 43 false alarms "
         "on 148 policies, because safe policies contain harmless Deny statements."),
        ("Generative AI needs fine-tuning here. ", "The zero-shot LLM is useless (0.233); seven minutes of LoRA "
         "training make it as accurate as the best systems and it keeps a valid JSON format."),
        ("Accuracy on the verdict is not the same as a good explanation. ", "Neural models find that something is "
         "wrong but name the wrong flaw more often than XGBoost or rules."),
        ("Rules generalise best; models are better on real data. ", "On unseen styles rules win, while on the real "
         "policies learned models edge ahead, because the real labels contain exceptions that rules do not encode."),
        ("Datasets can leak. ", "Statement names gave away the label; without removing them, scores would be inflated."),
    ])

    d.add_heading("9. Limitations", 1)
    bullets(d, [
        "The main IAM dataset is synthetic and template-based; high scores show that a model learned the generator.",
        "Test sets are small (45 misconfigured synthetic policies, 40 challenge policies, 295 real policies), so "
        "confidence intervals are wide; the challenge set was written by the same person who wrote the rules.",
        "The neural models were trained once (seed 42); differences of one or two points are within noise. "
        "They were not trained on the real IAM policies.",
        "Real-policy and Terraform labels are scanner verdicts, not human audits.",
        "CodeBERT truncates long Terraform files to 512 tokens; the Terraform rules do not resolve variables or modules.",
    ])

    d.add_heading("10. Conclusion and future work", 1)
    para(d, "We built and fairly compared security rules, classical ML, a fine-tuned encoder and a LoRA-tuned "
            "generative LLM for cloud misconfiguration detection. On synthetic IAM policies the top systems are "
            "statistically tied at 0.99 macro-F1; fine-tuning turns a useless zero-shot LLM into one of the best "
            "detectors; rules generalise best to unseen styles; and on real policies all methods drop sharply, "
            "with learned models slightly ahead. The most useful practical design is a hybrid: rules for precise, "
            "explainable findings and a learned model to catch what the rules miss.")
    para(d, "Future work: train CodeBERT and the LoRA model on the real policies and with several seeds (the "
            "notebook already supports this), use sliding windows for long Terraform files, collect human-audited "
            "labels, and let the LLM write the fix as well as the finding.")

    d.add_heading("11. Contribution of members", 1)
    table(d, ["Member", "Contribution"], [
        ["Umer Khan", "Project design, data pipelines, real IAM dataset, rule engines, classical models, "
                      "evaluation, GUI, report"],
        ["Ali Bhutto", "GPU training on Google Colab (CodeBERT for IAM and Terraform, Qwen2.5-Coder LoRA), notebook "
                "fixes for the final run, result export"],
    ], widths=[4, 12])

    d.add_heading("12. Repository and reproduction", 1)
    para(d, f"Repository: {REPO}")
    para(d, f"Live demo: {APP}")
    bullets(d, [
        "data/ - all datasets (data/README.md lists sources and licences)",
        "notebooks/ - the Colab training notebook and the executed notebooks of the runs",
        "cloudguard/ - the Python package (rules, features, training, evaluation)",
        "app/ - the Streamlit GUI; results/ - one JSON result file per system",
        "examples/ - sample IAM policy and Terraform files to upload in the GUI",
        "docs/ - this report, the proposal and the references",
    ])
    para(d, "Reproduce: pip install -r requirements.txt; python -m cloudguard.download --tf-train; "
            "python -m cloudguard.train_classical --task all; python -m cloudguard.real_iam; "
            "python -m cloudguard.train_real; streamlit run app/streamlit_app.py. GPU models: run "
            "notebooks/CloudGuard_Colab_Training.ipynb on a Colab T4.")

    d.add_heading("References", 1)
    bullets(d, REFERENCES, numbered=True)
    out = DOCS / "CloudGuard_AI_Final_Report.docx"
    d.save(out)
    return out


if __name__ == "__main__":
    make_figures()
    print(build_proposal())
    print(build_report())
