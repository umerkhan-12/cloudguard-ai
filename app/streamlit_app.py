"""CloudGuard AI - demo GUI.

    streamlit run app/streamlit_app.py

Pages: Overview, IAM policy scanner, Terraform scanner, Results (model vs
rules), Method and limits.  Works with whatever has been trained so far: the
rule engines need nothing, each model appears once its files exist.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cloudguard import config as C  # noqa: E402
from cloudguard import iam_data as D  # noqa: E402
from cloudguard import predict as P  # noqa: E402
from cloudguard import tf_data, tf_rules  # noqa: E402
from cloudguard.metrics import load_results  # noqa: E402

st.set_page_config(page_title="CloudGuard AI", page_icon=":shield:", layout="wide")

# One colour per system family, fixed order (never reassigned by rank or filter).
FAMILY = {"rules": "Security rules", "classical": "Classical ML", "neural": "Fine-tuned encoder",
          "generative": "Generative LLM", "hybrid": "Hybrid"}
FAMILY_COLOR = {"Security rules": "#2a78d6", "Classical ML": "#eb6834",
                "Fine-tuned encoder": "#1baf7a", "Generative LLM": "#eda100", "Hybrid": "#e87ba4"}
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
GOOD, BAD = "#0ca30c", "#d03b3b"
SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}

st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1600px; padding-left: 2.5rem; padding-right: 2.5rem;}
.cg-card {border: 1px solid #e1e0d9; border-radius: 10px; padding: 14px 16px; background: #fcfcfb;
          height: 100%;}
.cg-card h4 {margin: 0 0 6px 0; font-size: 0.82rem; font-weight: 600; color: #52514e;
             letter-spacing: .02em; text-transform: uppercase;}
.cg-verdict {font-size: 0.98rem; font-weight: 700; margin: 0; line-height: 1.25;}
.cg-grid {display: grid; grid-template-columns: repeat(auto-fill, minmax(165px, 1fr)); gap: 10px;
          margin: 4px 0 10px 0;}
.cg-grid .cg-card {height: auto; min-height: 104px; display: flex; flex-direction: column;
                   justify-content: space-between;}
.cg-tag {display: inline-block; margin-top: 4px; font-size: 0.72rem; color: #52514e; background: #f0efec;
         border-radius: 4px; padding: 0 6px;}
.cg-table {border-collapse: collapse; width: 100%; font-size: 0.84rem; margin: 4px 0 12px 0;}
.cg-table th {text-align: left; background: #f3f2ee; color: #52514e; font-weight: 600;}
.cg-table th, .cg-table td {border: 1px solid #e1e0d9; padding: 6px 10px; vertical-align: top;
                            word-break: break-word;}
.cg-findings {display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 10px;
              margin-bottom: 8px;}
.cg-finding {border: 1px solid #e1e0d9; border-left-width: 4px; border-radius: 8px; padding: 8px 12px;
             margin: 0; background: #fcfcfb;}
.cg-finding p {margin: 3px 0 0 0; font-size: 0.85rem; color: #0b0b0b;}
.cg-finding .cg-meta {font-size: 0.78rem; color: #52514e;}
.cg-sev {display: inline-block; font-size: 0.7rem; font-weight: 700; letter-spacing: .04em; color: #fff;
         border-radius: 4px; padding: 1px 7px; margin-right: 6px;}
.cg-sub {font-size: 0.85rem; color: #52514e; margin: 4px 0 0 0;}
.cg-chip {display: inline-block; border: 1px solid #c3c2b7; border-radius: 999px; padding: 1px 10px;
          margin: 2px 4px 2px 0; font-size: 0.8rem; color: #0b0b0b; background: #f9f9f7;}
.cg-banner {border-radius: 10px; padding: 12px 16px; margin: 4px 0 14px 0; font-weight: 600;}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------- data
def _results_stamp() -> float:
    return max((p.stat().st_mtime for p in C.RESULTS.glob("*.json")), default=0.0)


@st.cache_data(show_spinner=False)
def results(stamp: float) -> dict:   # `stamp` (no leading underscore) is part of the cache key
    return load_results(C.RESULTS)


@st.cache_data(show_spinner=False)
def iam_samples() -> dict:
    out = {"test": [], "ood": []}
    if C.IAM_JSON.exists():
        out["test"] = D.load_splits()["test"]
    if C.IAM_OOD.exists():
        out["ood"] = D.load_ood()
    return out


@st.cache_data(show_spinner=False)
def tf_samples() -> pd.DataFrame:
    if not C.TF_GOLD.exists():
        return pd.DataFrame(columns=["tf_code", "rules"])
    df = tf_data.load_csv(C.TF_GOLD)
    df = df[df["tf_code"].str.len().between(150, 4000)]
    bad = df[df["rules"].apply(len) > 0].head(40)
    ok = df[df["rules"].apply(len) == 0].head(15)
    return pd.concat([bad, ok]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def real_samples() -> list:
    """Real IAM test policies (built locally by `python -m cloudguard.real_iam`)."""
    from cloudguard import real_iam
    if not (real_iam.REAL_PROCESSED.exists() and real_iam.REAL_SPLITS.exists()):
        return []
    return real_iam.load_real_splits()["test"]


RES = results(_results_stamp())


def systems(task: str) -> list[dict]:
    order = ["rules", "classical", "neural", "generative", "hybrid"]
    rows = [r for r in RES.values() if r.get("task") == task and "binary" in r]
    return sorted(rows, key=lambda r: (order.index(r["family"]), r["system"]))


def short(system: str) -> str:
    """Compact system name for chart axes."""
    if "rare-flaw boost" in system.lower():      # (XGBoost also contains "boost")
        return "LLM + LoRA + boost" if "LoRA" in system else "CodeBERT + boost"
    if "windows" in system.lower():
        return "CodeBERT (windows)"
    for key, name in (("Expert rules", "Expert rules"), ("Naive rules", "Naive rules"),
                      ("XGBoost (", "XGBoost"), ("TF-IDF", "TF-IDF + LR"), ("Hybrid", "Hybrid"),
                      ("zero-shot", "LLM zero-shot"), ("LoRA", "LLM + LoRA"),
                      ("Fine-tuned", "CodeBERT"), ("Lightweight rules", "Our rules")):
        if key in system:
            return name
    return system


# ------------------------------------------------------------------ helpers
def verdict_card(title: str, verdict: int | None, sub: str = "") -> str:
    if verdict is None:
        body = '<p class="cg-verdict" style="color:#898781">Not trained yet</p>'
    elif verdict:
        body = f'<p class="cg-verdict" style="color:{BAD}">&#9888; Misconfigured</p>'
    else:
        body = f'<p class="cg-verdict" style="color:{GOOD}">&#10003; Compliant</p>'
    return f'<div class="cg-card"><h4>{title}</h4>{body}<p class="cg-sub">{sub}</p></div>'


def cards_grid(cards, positive: str = "Misconfigured", negative: str = "Compliant") -> str:
    """One responsive grid of verdict cards: equal heights, no clipped text."""
    html = []
    for name, v, sub in cards:
        card = verdict_card(name, v, "")
        card = card.replace("Misconfigured", positive).replace("Compliant", negative)
        if sub:
            tag = "recorded run" if sub.startswith("recorded") else sub
            card = card.replace('<p class="cg-sub"></p>', f'<p class="cg-sub">{tag}</p>')
        html.append(card)
    return '<div class="cg-grid">' + "".join(html) + "</div>"


def show_text_table(df: pd.DataFrame) -> None:
    """Table whose long text wraps (st.dataframe truncates it); no index column."""
    st.markdown(df.reset_index(drop=True).to_html(index=False, escape=True, classes="cg-table",
                                                  border=0, float_format=lambda v: f"{v:.3f}"),
                unsafe_allow_html=True)


SEV_COLOR = {"critical": "#d03b3b", "high": "#eb6834", "medium": "#c98500", "low": "#898781"}


def finding_cards(items: list[dict]) -> None:
    """Findings as stacked cards: readable in a narrow column.  Keys: severity, title, meta, detail, fix."""
    html = []
    for f in items:
        color = SEV_COLOR.get(f.get("severity", "low"), "#898781")
        sev = f'<span class="cg-sev" style="background:{color}">{f.get("severity", "").upper()}</span>'             if f.get("severity") else ""
        html.append(f'<div class="cg-finding" style="border-left-color:{color}">'
                    f'{sev}<b>{f["title"]}</b> <span class="cg-meta">{f.get("meta", "")}</span>'
                    f'<p>{f.get("detail", "")}</p>'
                    + (f'<p class="cg-meta">Fix: {f["fix"]}</p>' if f.get("fix") else "") + "</div>")
    st.markdown('<div class="cg-findings">' + "".join(html) + "</div>", unsafe_allow_html=True)


def chips(items) -> str:
    def esc(x) -> str:        # keep Markdown from eating '*' and '_' inside the chip
        return (str(x).replace("&", "&amp;").replace("<", "&lt;").replace("*", "&#42;")
                .replace("_", "&#95;").replace("`", "&#96;"))
    return "".join(f'<span class="cg-chip">{esc(i)}</span>' for i in items) or         '<span class="cg-sub">none</span>'


def overall_verdict(flagged: int, total: int, risky: str, safe: str, top_fix: str = "") -> None:
    """One plain-language answer at the top of a scan: is this risky or not?"""
    if flagged == 0:
        bg, fg, icon = "#e8f6e8", "#006300", "&#10003;"
        head, body = safe, f"None of the {total} detectors found a problem."
    elif flagged == total:
        bg, fg, icon = "#fbeaea", BAD, "&#9888;"
        head, body = risky, f"All {total} detectors flag it."
    else:
        bg, fg, icon = "#fff4e0", "#9a5b00", "&#9888;"
        head = f"Possibly {risky.lower()}"
        body = f"{flagged} of {total} detectors flag it. Check the findings below."
    fix = f"<div style='font-weight:400;margin-top:4px'>First fix: {top_fix}</div>" if top_fix else ""
    st.markdown(f'<div class="cg-banner" style="background:{bg};color:{fg};font-size:1.15rem">'
                f'{icon} <b>{head}</b> &nbsp;<span style="font-weight:400">{body}</span>{fix}</div>',
                unsafe_allow_html=True)


def upload_text(label: str, types: list[str], multiple: bool = False):
    """Read uploaded file(s) as text. Returns (text, key) or (None, None) before an upload."""
    files = st.file_uploader(label, type=types, accept_multiple_files=multiple)
    if not files:
        return None, None
    files = files if multiple else [files]
    parts = []
    for f in files:
        raw = f.getvalue().decode("utf-8", errors="replace")
        parts.append(f"# ---- {f.name}\n{raw}" if multiple and len(files) > 1 else raw)
    key = "|".join(f"{f.name}:{f.size}" for f in files)
    return "\n\n".join(parts), key


def report_button(name: str, report: dict) -> None:
    st.download_button("Download this scan as JSON", json.dumps(report, indent=2, default=str),
                        file_name=f"cloudguard_{name}_scan.json", mime="application/json")


def truth_banner(label: int, tags: list[str]) -> None:
    if label:
        st.markdown(f'<div class="cg-banner" style="background:#fbeaea;color:{BAD}">'
                    f'&#9888; Ground truth: misconfigured &nbsp; {chips(tags)}</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="cg-banner" style="background:#e8f6e8;color:#006300">'
                    f'&#10003; Ground truth: compliant</div>', unsafe_allow_html=True)


def _axes(df: pd.DataFrame, value: str, label: str, title: str, domain) -> alt.Chart:
    return alt.Chart(df).encode(
        y=alt.Y(f"{label}:N", sort=None, title=None,
                axis=alt.Axis(labelLimit=330, labelColor=INK, ticks=False, domain=False)),
        x=alt.X(f"{value}:Q", title=title, scale=alt.Scale(domain=list(domain), nice=False),
                axis=alt.Axis(gridColor=GRID, domainColor="#c3c2b7", labelColor=MUTED,
                              titleColor=MUTED, tickCount=5)))


def _family_color(df: pd.DataFrame, color_by: str | None):
    if not color_by:
        return alt.value(FAMILY_COLOR["Security rules"])
    present = [f for f in FAMILY_COLOR if f in set(df[color_by])]
    return alt.Color(f"{color_by}:N", title=None,
                     scale=alt.Scale(domain=present, range=[FAMILY_COLOR[f] for f in present]),
                     legend=alt.Legend(orient="top", labelColor=INK, columns=3, labelLimit=150))


def hbar(df: pd.DataFrame, value: str, label: str, title: str,
         color_by: str | None = "Family") -> alt.Chart:
    """Horizontal bars from a zero baseline, value printed at the bar end."""
    base = _axes(df, value, label, title, (0, 1.18))
    tips = [alt.Tooltip(f"{label}:N"), alt.Tooltip(f"{value}:Q", format=".3f")]
    bars = base.mark_bar(height=18, cornerRadiusEnd=4).encode(
        color=_family_color(df, color_by), tooltip=tips)
    text = base.mark_text(align="left", dx=6, color=INK, fontSize=12).encode(
        text=alt.Text(f"{value}:Q", format=".3f"))
    return alt.layer(bars, text).properties(height=34 * len(df) + 115).configure_view(stroke=None)


def dotplot(df: pd.DataFrame, value: str, label: str, title: str, lo: str, hi: str,
            domain=None, color_by: str | None = "Family") -> alt.Chart:
    """Point estimate with its interval.  Dots (unlike bars) may use a cut axis."""
    if domain is None:
        domain = (max(0.0, float(np.floor((df[lo].min() - 0.04) * 10) / 10)), 1.12)   # room for labels
    base = _axes(df, value, label, title, domain)
    tips = [alt.Tooltip(f"{label}:N"), alt.Tooltip(f"{value}:Q", format=".3f"),
            alt.Tooltip(f"{lo}:Q", format=".3f", title="95% interval low"),
            alt.Tooltip(f"{hi}:Q", format=".3f", title="95% interval high")]
    scale = alt.Scale(domain=list(domain), nice=False)
    span = base.mark_rule(strokeWidth=3, color="#c3c2b7", clip=True).encode(
        x=alt.X(f"{lo}:Q", scale=scale), x2=f"{hi}:Q", tooltip=tips)
    dots = base.mark_point(filled=True, size=150, opacity=1, stroke="#fcfcfb", strokeWidth=2,
                           clip=True).encode(color=_family_color(df, color_by), tooltip=tips)
    text = base.mark_text(align="left", dx=9, color=INK, fontSize=12).encode(
        x=alt.X(f"{hi}:Q", scale=scale), text=alt.Text(f"{value}:Q", format=".3f"))
    return alt.layer(span, dots, text).properties(height=38 * len(df) + 115).configure_view(
        stroke=None)


def metric_table(rows: list[dict], split: str = "test") -> pd.DataFrame:
    out = []
    for r in rows:
        b = r["binary"].get(split)
        if not b:
            continue
        out.append({"System": r["system"], "Family": FAMILY[r["family"]],
                    "Macro-F1": b["macro_f1"], "CI low": b["macro_f1_ci95"][0],
                    "CI high": b["macro_f1_ci95"][1], "Precision": b["precision"],
                    "Recall": b["recall"], "F1": b["f1"],
                    "PR-AUC": None if r["family"] == "rules" else b.get("pr_auc"),   # yes/no output: no ranking
                    "False alarms": b["confusion"]["fp"], "Missed": b["confusion"]["fn"]})
    return pd.DataFrame(out)


def show_table(df: pd.DataFrame, pct_cols=()) -> None:
    df = df.copy()
    for c in df.columns:                       # a column with gaps would show "None": print a dash
        if df[c].dtype.kind == "f" and df[c].isna().any():
            df[c] = df[c].map(lambda v: "-" if pd.isna(v) else f"{v:.3f}")
    fmt = {c: st.column_config.NumberColumn(format="%.3f") for c in df.columns
           if df[c].dtype.kind == "f"}
    st.dataframe(df, hide_index=True, width="stretch", column_config=fmt)


# ================================================================== pages
def page_overview() -> None:
    st.title("CloudGuard AI")
    st.markdown("**Detecting risky AWS IAM policies and Terraform configurations with machine "
                "learning, and comparing the models against security rules.**")
    st.info("**Try it in 30 seconds.** 1. Open **IAM policy scanner** or **Terraform scanner** in the "
            "left menu. 2. Pick a sample, paste your own, or choose **Upload a file** (a sample file "
            "to download is offered there). 3. Read the coloured verdict at the top: green = safe, "
            "red = risky, amber = the detectors disagree. The findings below say what is wrong and "
            "how to fix it.")
    iam = metric_table(systems("iam"))
    tf = systems("terraform")
    c = st.columns(4)
    if len(iam):
        top = iam["Macro-F1"].max()
        tied = iam[iam["Macro-F1"] >= top - 5e-4]
        best = tied.iloc[0]
        rules = iam[iam["System"].str.startswith("Expert")]
        naive = iam[iam["System"].str.startswith("Naive")]
        c[0].metric("Top IAM score (macro-F1)", f"{best['Macro-F1']:.3f}",
                    f"{len(tied)} systems tie" if len(tied) > 1 else best["System"],
                    delta_color="off", delta_arrow="off")
        if len(rules):
            c[1].metric("Expert rules (macro-F1)", f"{rules.iloc[0]['Macro-F1']:.3f}",
                        "11 hand-written checks", delta_color="off", delta_arrow="off")
        if len(naive):
            c[2].metric("Naive wildcard rule", f"{naive.iloc[0]['Macro-F1']:.3f}",
                        f"{int(naive.iloc[0]['False alarms'])} false alarms", delta_color="off", delta_arrow="off")
    if tf:
        best_tf = max(tf, key=lambda r: r["multilabel"]["test_common_rules"]["micro_f1"])
        c[3].metric("Best Terraform (micro-F1)",
                    f"{best_tf['multilabel']['test_common_rules']['micro_f1']:.3f}",
                    best_tf["system"], delta_color="off", delta_arrow="off")
    if not len(iam):
        st.warning("No results yet. Run `python -m cloudguard.train_classical --task all` first.")
    real = metric_table(systems("iam_real"))
    if len(real):
        stats_r = RES.get("iamreal_dataset_stats", {})
        st.markdown("**On real GitHub policies** (labelled by the tfsec wildcard rule)")
        rc = st.columns(4)
        top_r = real.sort_values("Macro-F1", ascending=False).iloc[0]
        rc[0].metric("Best real-data score (macro-F1)", f"{top_r['Macro-F1']:.3f}", short(top_r["System"]),
                     delta_color="off", delta_arrow="off")
        exp = real[real["System"].str.startswith("Expert")]
        if len(exp):
            rc[1].metric("Expert rules", f"{exp.iloc[0]['Macro-F1']:.3f}", "wildcard checks",
                         delta_color="off", delta_arrow="off")
        syn = real[real["System"].str.contains("SYNTHETIC")]
        if len(syn):
            rc[2].metric("Trained on synthetic data", f"{syn['Macro-F1'].max():.3f}", "tested on real policies",
                         delta_color="off", delta_arrow="off")
        rc[3].metric("Real policies", f"{stats_r.get('unique_policies', '?'):,}"
                     if isinstance(stats_r.get("unique_policies"), int) else "?",
                     f"from {sum(stats_r.get('terraform_files', {}).values()):,} Terraform files",
                     delta_color="off", delta_arrow="off")

    st.subheader("What the project does")
    a, b, c3 = st.columns(3)
    a.markdown("#### 1. Two kinds of input\n"
               "- **IAM policies** (JSON): who may do what in an AWS account.\n"
               "- **Terraform files**: infrastructure written as code.\n\n"
               "Both are where real cloud breaches start: one wildcard too many.")
    b.markdown("#### 2. Four kinds of detector\n"
               "- **Security rules**: hand-written checks, like a linter.\n"
               "- **Classical ML**: XGBoost and TF-IDF models.\n"
               "- **Fine-tuned CodeBERT**: reads the raw text.\n"
               "- **LoRA-tuned LLM**: *generates* the audit as JSON.")
    c3.markdown("#### 3. One fair comparison\n"
                "Same test data, same metrics for every detector: macro-F1, precision, recall, "
                "PR-AUC.\n\nPlus a hand-written challenge set to see what still works on "
                "policies the models never saw the style of.")

    st.subheader("What is trained on this machine")
    avail = P.available()

    def status(live: bool, key: str) -> str:
        if live:
            return "Ready (live)"
        return "Results recorded (model file not on this PC)" if key in RES else "Train on Colab"

    rows = [
        ("IAM", "Expert rules", "Ready", "no training needed"),
        ("IAM", "XGBoost", "Ready" if avail["iam_xgboost"] else "Missing", "train_classical (seconds, CPU)"),
        ("IAM", "TF-IDF + logistic regression", "Ready" if avail["iam_tfidf"] else "Missing", "train_classical"),
        ("IAM", "Fine-tuned CodeBERT", status(avail["iam_codebert"], "iam_codebert"), "Colab GPU notebook"),
        ("IAM", "LoRA-tuned LLM", status(avail["iam_llm_lora"], "iam_llm_lora"), "Colab GPU notebook"),
        ("Real IAM", "XGBoost + TF-IDF trained on real policies",
         "Ready" if (C.ARTIFACTS / "iam_real" / "xgboost" / "binary.json").exists() else "Missing",
         "train_real (minutes, CPU)"),
        ("Real IAM", "CodeBERT / LoRA LLM", status(False, "iamreal_codebert"), "Colab GPU notebook"),
        ("Terraform", "Lightweight rules", "Ready", "no training needed"),
        ("Terraform", "TF-IDF + logistic regression", "Ready" if avail["tf_tfidf"] else "Missing", "train_classical"),
        ("Terraform", "Fine-tuned CodeBERT", status(avail["tf_codebert"], "tf_codebert"), "Colab GPU notebook"),
    ]
    show_table(pd.DataFrame(rows, columns=["Input", "Detector", "Status", "How it is produced"]))


# ------------------------------------------------------------- IAM scanner
def page_iam() -> None:
    st.title("IAM policy scanner")
    st.caption("Upload a policy file, paste one, or pick a sample. Every detector scans it at once "
               "and the result updates as soon as you change the text (click outside the box or "
               "press Ctrl+Enter).")
    samples = iam_samples()
    left, right = st.columns([5, 6], gap="large")

    with left:
        source = st.radio("Policy source", ["Upload a file", "Dataset test sample",
                                            "Challenge set (hand-written)", "Paste my own"],
                          horizontal=True, index=1)
        rec = None
        uploaded, up_key = None, None
        if source == "Upload a file":
            uploaded, up_key = upload_text(
                "IAM policy (.json): a policy, an AWS 'PolicyDocument' wrapper, or a dataset record",
                ["json"])
            if uploaded is None:
                st.caption("No file? Download a sample to try: ")
                st.download_button("risky_policy.json", (ROOT / "examples" / "risky_policy.json")
                                   .read_text(encoding="utf-8"), "risky_policy.json")
                st.stop()
        elif source == "Dataset test sample" and samples["test"]:
            only_bad = st.toggle("Show misconfigured samples first", value=True)
            pool = sorted(samples["test"], key=lambda r: -r["label"] if only_bad else 0)
            rec = st.selectbox("Sample", pool, format_func=lambda r: r["entity_name"])
        elif source.startswith("Challenge") and samples["ood"]:
            rec = st.selectbox("Sample", samples["ood"],
                               format_func=lambda r: f"{r['entity_name']} - {r['note'][:60]}")
        default = uploaded if uploaded is not None else json.dumps(
            D.clean_policy(rec["policy_document"]) if rec else
            {"Version": "2012-10-17", "Statement": [
                {"Effect": "Allow", "Action": "s3:*", "Resource": "*"}]}, indent=2)
        box_key = f"up-{up_key}" if up_key else f"pol-{rec['profile_id'] if rec else 'own'}"
        text = st.text_area("Policy JSON (you can edit it; statement names are removed before scanning)",
                            default, height=300, key=box_key)
        ctx0 = D.record_context(rec) if rec else P.default_context()
        c1, c2, c3 = st.columns(3)
        env = c1.selectbox("Environment", ["prod", "staging", "dev", "sandbox"],
                           index=["prod", "staging", "dev", "sandbox"].index(ctx0["environment"]))
        entity = c2.selectbox("Entity", ["role", "user"],
                              index=["role", "user"].index(ctx0["entity_type"]))
        mfa = c3.toggle("MFA enabled", value=ctx0["mfa_enabled"])
        use_bert = st.toggle("Also run fine-tuned CodeBERT (slower on CPU)",
                             value=P.available()["iam_codebert"],
                             disabled=not P.available()["iam_codebert"])

    try:
        policy = D.parse_policy_input(text)
    except (ValueError, json.JSONDecodeError) as e:
        right.error(f"Cannot read this policy: {e}")
        return
    ctx = {**ctx0, "environment": env, "entity_type": entity, "mfa_enabled": mfa}
    scan = P.scan_iam(policy, ctx, use_codebert=use_bert)
    edited = rec is not None and D.policy_hash(policy) != D.policy_hash(rec["policy_document"])

    finds = sorted(scan["rules"]["findings"], key=lambda f: SEVERITY_ORDER[f["severity"]])
    with right:
        ag = scan["agreement"]
        overall_verdict(ag["flagged_by"], ag["systems"], "Misconfigured", "Looks safe",
                        finds[0]["fix"] if finds else "")
        if rec and not edited:
            truth_banner(rec["label"], rec.get("vulnerabilities", []))
            if rec.get("note"):
                st.caption(f"Why: {rec['note']}")
        elif edited:
            st.info("You edited the sample, so its original label no longer applies.")

        cards = [("Expert rules", scan["rules"]["verdict"],
                  f"{len(scan['rules']['findings'])} finding(s)")]
        for key, name in (("xgboost", "XGBoost"), ("tfidf", "TF-IDF + LR"),
                          ("codebert", "CodeBERT")):
            if key in scan:
                cards.append((name, scan[key]["verdict"], f"risk score {scan[key]['score']:.2f}"))
        stored = {}
        if rec and not edited:
            for r in systems("iam"):
                if r["family"] in ("neural", "generative"):
                    p = (r.get("test_predictions") or {}).get(rec["profile_id"]) or \
                        (r.get("ood_predictions") or {}).get(rec["profile_id"])
                    if p and not (r["family"] == "neural" and "codebert" in scan):
                        stored[short(r["system"])] = p
        for name, p in stored.items():
            cards.append((name, p["verdict"], "recorded run"))
        st.markdown("**What each detector says**")
        st.markdown(cards_grid(cards), unsafe_allow_html=True)
        st.write("")
        report_button("iam", {"policy": policy, "context": ctx, "scan": scan})

    # full-width details below the two columns
    st.subheader("Rule findings")
    if finds:
        finding_cards([{"severity": f["severity"], "title": f["title"],
                        "meta": f"{f['rule_id']} &middot; " + ("whole policy" if f["statement"] < 0
                                                              else f"statement #{f['statement'] + 1}"),
                        "detail": f["detail"], "fix": f["fix"]} for f in finds])
    else:
        st.write("No rule fired.")

    if "xgboost" in scan:
        st.subheader("What the XGBoost model looked at")
        x = scan["xgboost"]
        st.markdown("Predicted vulnerability tags: " + chips(x["tags"]), unsafe_allow_html=True)
        why = pd.DataFrame(x["why"])
        if len(why):
            why["Direction"] = why["effect"].apply(
                lambda e: "raises risk" if e > 0 else "lowers risk")
            why["Feature"] = why.apply(lambda r: f"{r['feature']} = {r['value']:g}", axis=1)
            chart = alt.Chart(why).mark_bar(height=16, cornerRadiusEnd=4).encode(
                y=alt.Y("Feature:N", sort=None, title=None,
                        axis=alt.Axis(labelLimit=340, labelColor=INK, ticks=False, domain=False,
                                      labelOverlap=False, labelFontSize=12)),
                x=alt.X("effect:Q", title="contribution to the risk score (log-odds)",
                        axis=alt.Axis(gridColor=GRID, labelColor=MUTED, titleColor=MUTED)),
                color=alt.Color("Direction:N", title=None, scale=alt.Scale(
                    domain=["raises risk", "lowers risk"],
                    range=["#eb6834", "#2a78d6"]), legend=alt.Legend(orient="top")),
                tooltip=["Feature", alt.Tooltip("effect:Q", format="+.2f"), "Direction"],
            ).properties(height=44 * len(why) + 70).configure_view(stroke=None)
            st.altair_chart(chart, width="stretch")
    if "tfidf" in scan and scan["tfidf"]["why"]:
        with st.expander("Tokens the text model reacted to"):
            show_table(pd.DataFrame(scan["tfidf"]["why"]).rename(
                columns={"token": "Token", "effect": "Weight towards misconfigured"}))


# ----------------------------------------------------------- real IAM scanner
def page_real_iam() -> None:
    st.title("Real IAM scanner")
    st.caption("Policies written by real engineers on GitHub (extracted from Terraform files). "
               "The 'truth' is the tfsec wildcard rule; the detectors here are the ones trained on "
               "real policies.")
    samples = real_samples()
    if not samples:
        st.info("The real-policy dataset is not on this machine. Build it with "
                "`python -m cloudguard.real_iam` (needs the Terraform CSVs from "
                "`python -m cloudguard.download --tf-train`).")
        return
    left, right = st.columns([5, 6], gap="large")
    with left:
        flagged_first = st.toggle("Show flagged policies first", value=True)
        pool = sorted(samples, key=lambda r: -r["label"] if flagged_first else 0)
        rec = st.selectbox("Real policy (test split)", pool,
                           format_func=lambda r: f"{r['entity_name']}  ({'flagged' if r['label'] else 'clean'})")
        text = st.text_area("Policy JSON (unresolved Terraform references appear as REF)",
                            json.dumps(D.clean_policy(rec["policy_document"]), indent=2), height=380,
                            key=f"real-{rec['profile_id']}")
    try:
        policy = D.parse_policy_input(text)
    except (ValueError, json.JSONDecodeError) as e:
        right.error(f"Cannot read this policy: {e}")
        return
    scan = P.scan_real(policy)
    edited = D.policy_hash(policy) != D.policy_hash(rec["policy_document"])
    with right:
        if not edited:
            if rec["label"]:
                st.markdown('<div class="cg-banner" style="background:#fbeaea;color:#d03b3b">'
                            '&#9888; Scanner label: the wildcard rule fired</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="cg-banner" style="background:#e8f6e8;color:#006300">'
                            '&#10003; Scanner label: no wildcard finding</div>', unsafe_allow_html=True)
            st.caption(f"Written in Terraform as `{rec['source']}`; {rec['copies']} identical cop"
                       f"{'y' if rec['copies'] == 1 else 'ies'} found in the dataset.")
        else:
            st.info("You edited the policy, so its original label no longer applies.")
        cards = [("Expert rules", scan["rules"]["verdict"], f"{len(scan['rules']['findings'])} finding(s)"),
                 ("Naive rules", scan["naive"]["verdict"], "any '*' or NotAction")]
        for key, name in (("xgboost", "XGBoost (real)"), ("tfidf", "TF-IDF + LR (real)")):
            if key in scan:
                cards.append((name, scan[key]["verdict"], f"score {scan[key]['score']:.2f}"))
        if not edited:
            for r in systems("iam_real"):
                if r["family"] in ("neural", "generative"):
                    pr = (r.get("test_predictions") or {}).get(rec["profile_id"])
                    if pr:
                        cards.append((short(r["system"]), pr["verdict"], "recorded run"))
        st.markdown(cards_grid(cards, "Flagged", "Clean"), unsafe_allow_html=True)
        ag = scan["agreement"]
        st.write("")
        if ag["unanimous"]:
            st.success(f"All {ag['systems']} live detectors agree.")
        else:
            st.warning(f"Detectors disagree: {ag['flagged_by']} of {ag['systems']} flag this policy.")

    # full-width details below the two columns
    st.subheader("Rule findings")
    if scan["rules"]["findings"]:
        finding_cards([{"severity": f["severity"], "title": f["title"], "meta": f["rule_id"],
                        "detail": f["detail"], "fix": f["fix"]} for f in scan["rules"]["findings"]])
    else:
        st.write("No wildcard rule fired.")
    if "xgboost" in scan and scan["xgboost"]["why"]:
        st.subheader("What the XGBoost model looked at")
        why = pd.DataFrame(scan["xgboost"]["why"])
        why["Direction"] = why["effect"].apply(lambda e: "raises risk" if e > 0 else "lowers risk")
        why["Feature"] = why.apply(lambda r: f"{r['feature']} = {r['value']:g}", axis=1)
        st.altair_chart(alt.Chart(why).mark_bar(height=16, cornerRadiusEnd=4).encode(
            y=alt.Y("Feature:N", sort=None, title=None,
                    axis=alt.Axis(labelLimit=340, labelColor=INK, ticks=False, domain=False,
                                      labelOverlap=False, labelFontSize=12)),
            x=alt.X("effect:Q", title="contribution (log-odds)",
                    axis=alt.Axis(gridColor=GRID, labelColor=MUTED, titleColor=MUTED)),
            color=alt.Color("Direction:N", title=None, scale=alt.Scale(
                domain=["raises risk", "lowers risk"], range=["#eb6834", "#2a78d6"]),
                legend=alt.Legend(orient="top")),
            tooltip=["Feature", alt.Tooltip("effect:Q", format="+.2f"), "Direction"],
        ).properties(height=44 * len(why) + 70).configure_view(stroke=None), width="stretch")


# ------------------------------------------------------- Terraform scanner
def page_terraform() -> None:
    st.title("Terraform scanner")
    st.caption("The dataset's labels come from the tfsec and Terrascan scanners. So here the "
               "question is: how well do a few dozen hand-written checks, and a model that only "
               "reads the text, reproduce a full scanner?")
    samples = tf_samples()
    left, right = st.columns([5, 6], gap="large")
    with left:
        source = st.radio("Source", ["Upload .tf files", "Gold test sample", "Paste my own"],
                          horizontal=True, index=1)
        row = None
        uploaded, up_key = None, None
        if source.startswith("Upload"):
            uploaded, up_key = upload_text("Terraform files (.tf), one or several", ["tf", "txt"],
                                           multiple=True)
            if uploaded is None:
                st.caption("No file? Download a sample to try:")
                st.download_button("insecure_example.tf", (ROOT / "examples" / "insecure_example.tf")
                                   .read_text(encoding="utf-8"), "insecure_example.tf")
                st.stop()
        elif source == "Gold test sample" and len(samples):
            def label(i):
                r = samples.iloc[i]
                types = sorted({b.type for b in tf_rules.parse_blocks(r["tf_code"])})[:3]
                state = f"{len(r['rules'])} violation(s)" if r["rules"] else "clean"
                return f"#{i + 1}  {', '.join(types) or 'snippet'}  ({state})"
            idx = st.selectbox("Sample", range(len(samples)), format_func=label)
            row = samples.iloc[idx]
        default = uploaded if uploaded is not None else row["tf_code"] if row is not None else (
            'resource "aws_s3_bucket" "logs" {\n  bucket = "my-app-logs"\n}\n\n'
            'resource "aws_security_group" "web" {\n  name = "web"\n  ingress {\n'
            '    from_port   = 22\n    to_port     = 22\n    protocol    = "tcp"\n'
            '    cidr_blocks = ["0.0.0.0/0"]\n  }\n}\n')
        code = st.text_area("Terraform code (you can edit it)", default, height=340,
                            key=f"up-{up_key}" if up_key else f"tf-{idx if row is not None else 'own'}")
        use_bert = st.toggle("Also run fine-tuned CodeBERT (slower on CPU)",
                             value=P.available()["tf_codebert"],
                             disabled=not P.available()["tf_codebert"])
    if not code.strip():
        right.info("Paste some Terraform code to scan.")
        return
    scan = P.scan_terraform(code, use_codebert=use_bert)
    truth = set(row["rules"]) if row is not None and code == row["tf_code"] else None

    with right:
        cards = [("Lightweight rules", scan["rules"]["verdict"],
                  f"{len(scan['rules']['rules'])} rule ID(s)")]
        for key, name in (("tfidf", "TF-IDF + LR"), ("codebert", "CodeBERT")):
            if key in scan:
                cards.append((name, scan[key]["verdict"],
                              f"any-violation score {scan[key]['score']:.2f}"))
        live = [v for _, v, _ in cards]
        tf_finds = sorted(scan["rules"]["findings"], key=lambda f: (
            SEVERITY_ORDER.get(f.get("severity", "medium"), 2), f["line"]))
        overall_verdict(sum(bool(v) for v in live), len(live), "Has violations", "Looks clean",
                        f"{tf_finds[0]['fix']} ({tf_finds[0]['resource']}, line {tf_finds[0]['line']})"
                        if tf_finds else "")
        if truth is not None:
            cards.insert(0, ("Scanner label (truth)", int(bool(truth)), f"{len(truth)} rule ID(s)"))
        st.markdown("**What each detector says**")
        st.markdown(cards_grid(cards, "Violations", "Clean"), unsafe_allow_html=True)
        report_button("terraform", {"scan": scan})
        st.markdown("Resources found: " + chips(scan["resources"][:10]), unsafe_allow_html=True)
        st.subheader("Rule findings")
        if scan["rules"]["findings"]:
            finding_cards([{"severity": f.get("severity"), "title": f["title"],
                            "meta": f"{f['rule_id']} &middot; {f['resource']} &middot; line {f['line']}",
                            "detail": "", "fix": f["fix"]} for f in tf_finds])
        else:
            st.write("No rule fired.")

    # full-width comparison below the two columns
    ids = set(scan["rules"]["rules"]) | (truth or set())
    for key in ("tfidf", "codebert"):
        if key in scan:
            ids |= set(scan[key]["rules"])
    if ids:
        st.subheader("Rule by rule: who flagged what")
        mark = lambda on: "yes" if on else "-"  # noqa: E731
        rows = []
        for rid in sorted(ids):
            r = {"Rule ID": rid, "Check": C.rule_title(rid)}
            if truth is not None:
                r["Scanner (truth)"] = mark(rid in truth)
            r["Our rules"] = mark(rid in scan["rules"]["rules"]) \
                if rid in tf_rules.IMPLEMENTED else "not covered"
            for key, name in (("tfidf", "TF-IDF + LR"), ("codebert", "CodeBERT")):
                if key in scan:
                    r[name] = mark(rid in scan[key]["rules"])
            rows.append(r)
        show_table(pd.DataFrame(rows))
    if "tfidf" in scan:
        with st.expander("Model's most likely rule IDs (with scores)"):
            show_table(pd.DataFrame(scan["codebert" if "codebert" in scan else "tfidf"]["ranked"])
                       .rename(columns={"rule": "Rule ID", "title": "Check", "score": "Score",
                                        "flagged": "Above threshold"}))


# ------------------------------------------------------------------ results
def page_results() -> None:
    st.title("Results: models vs security rules")
    iam_rows, tf_rows = systems("iam"), systems("terraform")
    if not iam_rows:
        st.warning("No results yet. Run `python -m cloudguard.train_classical --task all`.")
        return
    tabs = st.tabs(["IAM headline", "Per flaw", "Unseen styles", "Leakage",
                    "Terraform", "Fine-tuning", "Disagreements", "Real data"])

    # ---- headline -----------------------------------------------------------
    with tabs[0]:
        df = metric_table(iam_rows).sort_values("Macro-F1", ascending=False)
        stats = RES.get("iam_dataset_stats", {})
        n_te = stats.get("splits", {}).get("test", {})
        st.markdown(f"**Task:** is the policy misconfigured? Test split: {n_te.get('n', '?')} "
                    f"policies, {n_te.get('misconfigured', '?')} misconfigured. "
                    "Dots show macro-F1; the line is the 95% bootstrap interval for single runs, or "
                    "mean +/- std for systems trained with several seeds.")
        st.altair_chart(dotplot(df, "Macro-F1", "System", "macro-F1 on the test split",
                                "CI low", "CI high"), width="stretch")
        st.caption("The intervals overlap for the top systems: with a test set this small, "
                   "differences of one or two points are not statistically meaningful.")
        show_table(df.drop(columns=["CI low", "CI high"]))

        cv = RES.get("iam_cross_validation")
        if cv:
            st.subheader("5-fold cross-validation (all 1,000 policies)")
            cvd = pd.DataFrame([{"System": k, "Macro-F1 (mean)": v["macro_f1"]["mean"],
                                 "Std": v["macro_f1"]["std"], "Precision": v["precision"]["mean"],
                                 "Recall": v["recall"]["mean"]} for k, v in cv["systems"].items()])
            show_table(cvd.sort_values("Macro-F1 (mean)", ascending=False))
            st.caption("Each fold keeps identical policies together, so no policy is seen in both "
                       "training and testing.")

        curves = []
        for r in iam_rows:
            pc = r["binary"]["test"].get("pr_curve")
            if pc and not r["system"].startswith("Naive"):
                curves += [{"System": r["system"], "Recall": rc, "Precision": pr}
                           for pr, rc in zip(pc["precision"], pc["recall"])]
        if curves:
            st.subheader("Precision-recall curves")
            cdf = pd.DataFrame(curves)
            names = list(dict.fromkeys(cdf["System"]))
            palette = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
            line = alt.Chart(cdf).mark_line(strokeWidth=2).encode(
                x=alt.X("Recall:Q", scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(gridColor=GRID, labelColor=MUTED, titleColor=MUTED)),
                y=alt.Y("Precision:Q", scale=alt.Scale(domain=[0.2, 1.01]),
                        axis=alt.Axis(gridColor=GRID, labelColor=MUTED, titleColor=MUTED)),
                color=alt.Color("System:N", title=None, scale=alt.Scale(
                    domain=names, range=palette[:len(names)]),
                    legend=alt.Legend(orient="bottom", columns=2, labelLimit=400, labelColor=INK)),
                tooltip=["System", alt.Tooltip("Recall:Q", format=".2f"),
                         alt.Tooltip("Precision:Q", format=".2f")],
            ).properties(height=360).configure_view(stroke=None)
            st.altair_chart(line, width="stretch")

    # ---- per vulnerability --------------------------------------------------
    with tabs[1]:
        st.markdown("**Task:** which of the 11 vulnerability types are present? F1 per type, "
                    "per system. Darker = better.")
        cells = []
        for r in iam_rows:
            if r["system"].startswith("Naive"):
                continue
            for tag, m in r["multilabel"]["test"]["per_label"].items():
                cells.append({"System": short(r["system"]), "Vulnerability": C.IAM_VULN_INFO[tag][0],
                              "F1": m["f1"], "Support": m["support"]})
        cdf = pd.DataFrame(cells)
        base = alt.Chart(cdf).encode(
            x=alt.X("System:N", title=None, sort=None,
                    axis=alt.Axis(labelAngle=0, labelLimit=160, labelColor=INK, orient="top",
                                  ticks=False, domain=False)),
            y=alt.Y("Vulnerability:N", title=None, sort=None,
                    axis=alt.Axis(labelLimit=300, labelColor=INK)))
        heat = base.mark_rect(stroke="#fcfcfb", strokeWidth=2).encode(
            color=alt.Color("F1:Q", scale=alt.Scale(domain=[0, 1], range=["#cde2fb", "#0d366b"]),
                            legend=alt.Legend(title="F1", orient="right")),
            tooltip=["System", "Vulnerability", alt.Tooltip("F1:Q", format=".2f"), "Support"])
        txt = base.mark_text(fontSize=12).encode(
            text=alt.Text("F1:Q", format=".2f"),
            color=alt.condition("datum.F1 > 0.55", alt.value("#ffffff"), alt.value(INK)))
        st.altair_chart((heat + txt).properties(height=430).configure_view(stroke=None),
                        width="stretch")
        st.caption("The two hard types depend on context, not on a visible pattern: 'no MFA on "
                   "privileged operations' and 'guardrail conditions removed'. Rules cannot see "
                   "what was removed; the learned models pick up part of it.")
        ml = pd.DataFrame([{"System": r["system"],
                            "Macro-F1 (tags)": r["multilabel"]["test"]["macro_f1"],
                            "Micro-F1 (tags)": r["multilabel"]["test"]["micro_f1"],
                            "Exact match": r["multilabel"]["test"]["exact_match"]}
                           for r in iam_rows if not r["system"].startswith("Naive")])
        show_table(ml.sort_values("Macro-F1 (tags)", ascending=False))

    # ---- OOD ----------------------------------------------------------------
    with tabs[2]:
        st.markdown("**Does it still work on policies written by a person?** 40 hand-written "
                    "policies (20 safe, 20 risky) in real-world styles the training data never "
                    "used: other services, partial wildcards, trust policies.")
        te, ood = metric_table(iam_rows, "test"), metric_table(iam_rows, "ood")
        if len(ood):
            both = te[["System", "Family", "Macro-F1"]].merge(
                ood[["System", "Macro-F1", "False alarms", "Missed"]], on="System",
                suffixes=(" (dataset test)", " (challenge set)"))
            both["Drop"] = both["Macro-F1 (dataset test)"] - both["Macro-F1 (challenge set)"]
            both = both.sort_values("Macro-F1 (challenge set)", ascending=False)
            a, b = st.columns(2)
            a.altair_chart(hbar(both, "Macro-F1 (dataset test)", "System",
                                "macro-F1, dataset test split"), width="stretch")
            b.altair_chart(hbar(both, "Macro-F1 (challenge set)", "System",
                                "macro-F1, challenge set"), width="stretch")
            show_table(both)
            st.caption("The challenge set was written by the project author after the rule engine "
                       "was frozen. It is small and illustrative, not a benchmark: 40 policies "
                       "means one mistake moves the score by about 2.5 points.")

    # ---- leakage ------------------------------------------------------------
    with tabs[3]:
        leak, stats = RES.get("iam_leakage"), RES.get("iam_dataset_stats", {})
        st.markdown("**The dataset gives the answer away in the statement names.** "
                    f"{stats.get('positives_with_revealing_sid', '?')} of "
                    f"{stats.get('n_misconfigured', '?')} misconfigured policies contain a statement "
                    "named after its flaw (`AdminAccess`, `PassAnyRole`, `DeleteNoMFA` ...); "
                    f"{stats.get('negatives_with_revealing_sid', '?')} compliant policies do.")
        if leak:
            rows = [("Model that sees ONLY the statement names", leak["names_only_model"]),
                    ("Text model trained with names, tested with names",
                     leak["trained_with_sid_tested_with_sid"]),
                    ("Same model, names removed at test time",
                     leak["trained_with_sid_tested_without_sid"]),
                    ("Our text model (names removed everywhere)", leak["clean_model_no_sid"])]
            ldf = pd.DataFrame([{"Setting": n, "Macro-F1": m["macro_f1"], "Recall": m["recall"],
                                 "Missed": m["confusion"]["fn"]} for n, m in rows])
            st.altair_chart(hbar(ldf, "Macro-F1", "Setting", "macro-F1 on the test split",
                                 color_by=None), width="stretch")
            show_table(ldf)
            st.markdown("A model that never looks at permissions, only at names, scores as well as "
                        "a real one. And a model trained with names misses about twice as many risky "
                        "policies once the names are taken away. So every model in this project is trained and tested with statement "
                        "names removed and statement order normalised.")
            st.markdown("Most revealing tokens: " + chips(leak["top_leaky_tokens"]),
                        unsafe_allow_html=True)

    # ---- terraform ----------------------------------------------------------
    with tabs[4]:
        if not tf_rows:
            st.info("No Terraform results yet.")
        else:
            src = tf_rows[-1]["meta"].get("train_source", "")
            st.markdown("**Task:** reproduce the scanner's findings from raw Terraform text. "
                        f"Test set: the published gold split. Models trained on: {src}.")
            tdf = pd.DataFrame([{
                "System": r["system"], "Family": FAMILY[r["family"]],
                "Any violation (macro-F1)": r["binary"]["test"]["macro_f1"],
                "Shared rules (micro-F1)": r["multilabel"]["test_common_rules"]["micro_f1"],
                "Shared rules (macro-F1)": r["multilabel"]["test_common_rules"]["macro_f1"],
                "All learned rules (micro-F1)": r["multilabel"]["test"]["micro_f1"],
                "Training rows": r["meta"].get("n_train")} for r in tf_rows])
            a, b = st.columns(2)
            a.altair_chart(hbar(tdf, "Any violation (macro-F1)", "System",
                                "any violation, macro-F1"), width="stretch")
            b.altair_chart(hbar(tdf, "Shared rules (micro-F1)", "System",
                                "which rule IDs, micro-F1"), width="stretch")
            show_table(tdf)
            st.caption(f"'Shared rules' = the {tf_rows[0]['meta'].get('n_common_rules')} rule IDs "
                       "that both our hand-written checks and the models cover, the like-for-like "
                       "comparison. Remember the labels were made by a rule-based scanner, so rules "
                       "have a home advantage here.")
            per = []
            for r in tf_rows:
                for rid, m in r["multilabel"]["test_common_rules"]["per_label"].items():
                    per.append({"Rule ID": rid, "Check": C.rule_title(rid), "System": r["system"],
                                "F1": m["f1"], "Support": m["support"]})
            pdf = pd.DataFrame(per).pivot_table(index=["Rule ID", "Check", "Support"],
                                                columns="System", values="F1").reset_index()
            st.subheader("F1 per rule ID")
            show_table(pdf.sort_values("Support", ascending=False))

    # ---- fine-tuning --------------------------------------------------------
    with tabs[5]:
        neural = [r for r in RES.values() if r.get("family") in ("neural", "generative")]
        if not neural:
            st.info("Nothing here yet. Run the Colab notebook "
                    "(`notebooks/CloudGuard_Colab_Training.ipynb`) on a GPU, then copy the "
                    "downloaded `results/` and `artifacts/` folders into this project.")
        for prefix, title in (("iam", "synthetic IAM"), ("iamreal", "real IAM")):
            zs, lora = RES.get(f"{prefix}_llm_zeroshot"), RES.get(f"{prefix}_llm_lora")
            if not (zs and lora):
                continue
            st.subheader(f"Generative LLM on {title}: before and after LoRA fine-tuning")
            m = lora["meta"]
            seeds_note = (f" Mean over {m['n_seeds']} seeds." if m.get("n_seeds", 1) > 1 else "")
            st.markdown(f"Base model `{m.get('model')}`. LoRA trains "
                        f"{m.get('trainable_params', 0) / 1e6:.1f}M of "
                        f"{m.get('total_params', 0) / 1e6:.0f}M parameters "
                        f"({100 * m.get('trainable_params', 0) / max(1, m.get('total_params', 1)):.2f}%) "
                        f"in {m.get('train_seconds', 0) / 60:.1f} minutes per run.{seeds_note}")
            c = st.columns(4)
            for col, name, key in ((c[0], "Macro-F1", "macro_f1"), (c[1], "Precision", "precision"),
                                   (c[2], "Recall", "recall")):
                before, after = zs["binary"]["test"][key], lora["binary"]["test"][key]
                col.metric(name, f"{after:.3f}", f"{after - before:+.3f} vs zero-shot")
            c[3].metric("Valid JSON answers", f"{lora['meta'].get('valid_json_rate', 0):.0%}",
                        f"{lora['meta'].get('valid_json_rate', 0) - zs['meta'].get('valid_json_rate', 0):+.0%} vs zero-shot")
            ex = pd.DataFrame([{"Expected": a_["truth"], "Zero-shot answer": b_["generated"],
                                "After LoRA": a_["generated"]}
                               for a_, b_ in zip(lora["meta"].get("examples", []),
                                                 zs["meta"].get("examples", []))])
            if len(ex):
                st.markdown("Example answers on test policies:")
                show_text_table(ex)
        hist = []
        for r in neural:
            for h in r["meta"].get("history", []):
                hist.append({"Model": f"{r['task']}: {r['system']}", "Epoch": h["epoch"],
                             "Training loss": h["train_loss"]})
        if hist:
            st.subheader("Training loss per epoch")
            hdf = pd.DataFrame(hist)
            for name, g in hdf.groupby("Model"):
                st.markdown(f"**{name}**")
                st.altair_chart(alt.Chart(g).mark_line(point=alt.OverlayMarkDef(size=70),
                                                       strokeWidth=2, color="#2a78d6").encode(
                    x=alt.X("Epoch:O", axis=alt.Axis(labelAngle=0, labelColor=MUTED, titleColor=MUTED)),
                    y=alt.Y("Training loss:Q", axis=alt.Axis(gridColor=GRID, labelColor=MUTED,
                                                             titleColor=MUTED)),
                    tooltip=["Epoch", alt.Tooltip("Training loss:Q", format=".4f")],
                ).properties(height=220).configure_view(stroke=None), width="stretch")


    # ---- real data ----------------------------------------------------------
    with tabs[7]:
        real_rows = systems("iam_real")
        if not real_rows:
            st.info("No real-data results yet. Run `python -m cloudguard.real_iam` and then "
                    "`python -m cloudguard.train_real`.")
        else:
            stats = RES.get("iamreal_dataset_stats", {})
            sp = stats.get("splits", {})
            te = sp.get("test", {})
            st.markdown(
                f"**Real IAM policies harvested from {sum(stats.get('terraform_files', {}).values()):,} "
                f"real Terraform files on GitHub.** {stats.get('unique_policies', '?')} unique policies "
                f"({stats.get('positives', '?')} flagged). Label: does the **tfsec/Trivy wildcard rule** "
                f"(AVD-AWS-0057) fire? The split is grouped by policy shape so near-identical copies never "
                f"straddle train and test. Test split: {te.get('n', '?')} policies, "
                f"{te.get('flagged', '?')} flagged.")
            df = metric_table(real_rows).sort_values("Macro-F1", ascending=False)
            st.altair_chart(dotplot(df, "Macro-F1", "System", "macro-F1 on the real test split",
                                    "CI low", "CI high"), width="stretch")
            show_table(df.drop(columns=["CI low", "CI high"]))
            st.caption("The label is a scanner's verdict, not a human judgement, and the scanner has "
                       "exceptions (for example '*' on actions that cannot be scoped to a resource). "
                       "That is why real scores are far below the synthetic ones.")

            sub_rows = []
            for r in real_rows:
                ss = r["meta"].get("subsets", {})
                if ss:
                    sub_rows.append({"System": r["system"],
                                     **{f"{k.replace('_', ' ')} (n={v['n']})": v["macro_f1"] for k, v in ss.items()}})
            if sub_rows:
                st.subheader("Policies that are fully static vs policies with Terraform references")
                show_table(pd.DataFrame(sub_rows))
                st.caption("`REF` marks a variable or resource reference the scanner cannot resolve. "
                           "Macro-F1 here is computed within each group.")

            cv = RES.get("iamreal_cross_validation")
            if cv:
                st.subheader("5-fold cross-validation (grouped by policy shape)")
                cvd = pd.DataFrame([{"System": k, "Macro-F1 (mean)": v["macro_f1"]["mean"],
                                     "Std": v["macro_f1"]["std"], "Precision": v["precision"]["mean"],
                                     "Recall": v["recall"]["mean"]} for k, v in cv["systems"].items()])
                show_table(cvd.sort_values("Macro-F1 (mean)", ascending=False))

            pairs = [("Naive rules", "iam_rules_naive", "iamreal_rules_naive"),
                     ("Expert rules", "iam_rules_expert", "iamreal_rules_expert"),
                     ("XGBoost", "iam_xgboost", "iamreal_xgboost"),
                     ("TF-IDF + LR", "iam_tfidf_lr", "iamreal_tfidf_lr"),
                     ("CodeBERT", "iam_codebert", "iamreal_codebert"),
                     ("LLM + LoRA", "iam_llm_lora", "iamreal_llm_lora")]
            rows = []
            for name, k_syn, k_real in pairs:
                if k_syn in RES and k_real in RES:
                    a, b = RES[k_syn]["binary"]["test"]["macro_f1"], RES[k_real]["binary"]["test"]["macro_f1"]
                    rows.append({"System": name, "Synthetic test": a, "Real test": b, "Drop": a - b})
            if rows:
                st.subheader("Synthetic data vs real data")
                show_table(pd.DataFrame(rows))
                st.caption("Synthetic = 'is the policy misconfigured' (11 injected flaws); real = 'would the "
                           "scanner flag a wildcard'. The two tasks differ, so read the gap as 'real data is "
                           "much harder', not as a like-for-like loss.")
            st.markdown("**Transfer:** the rows named 'trained on SYNTHETIC policies' were never trained on "
                        "real data; they use their wildcard tags to answer the real question.")

    # ---- disagreements ------------------------------------------------------
    with tabs[6]:
        st.markdown("**Test policies where at least one detector is wrong.** This is the most "
                    "useful table for discussing strengths and weaknesses.")
        test = {r["profile_id"]: r for r in iam_samples()["test"]}
        cols = [r for r in iam_rows if r.get("test_predictions")
                and not r["system"].startswith("Naive") and r["key"] != "iam_llm_zeroshot"]
        rows = []
        for pid, rec in test.items():
            preds = {short(r["system"]): r["test_predictions"].get(pid, {}).get("verdict")
                     for r in cols}
            if any(v is not None and v != rec["label"] for v in preds.values()):
                row = {"Policy": rec["entity_name"],
                       "Truth": "misconfigured" if rec["label"] else "compliant",
                       "Injected flaws": ", ".join(rec.get("vulnerabilities", [])) or "-"}
                for name, v in preds.items():
                    row[name] = "-" if v is None else (
                        "correct" if v == rec["label"] else
                        "MISSED" if rec["label"] else "FALSE ALARM")
                rows.append(row)
        if rows:
            show_table(pd.DataFrame(rows))
            st.caption(f"{len(rows)} of {len(test)} test policies. Look each one up in the IAM "
                       "scanner page to see why.")
        else:
            st.write("Every detector is right on every test policy.")


# ------------------------------------------------------------------- method
def page_method() -> None:
    st.title("Method and limits")
    stats = RES.get("iam_dataset_stats", {})
    st.markdown(f"""
### Data
| Dataset | What it is | Size | Labels |
|---|---|---|---|
| AWS IAM Policy Configuration Profiles (Mendeley Data, DOI 10.17632/3pddspdv4v.1, CC BY 4.0) | Synthetic IAM policies | {stats.get('n_records', 1000)} policies, {stats.get('n_misconfigured', 300)} misconfigured | compliant / misconfigured + 11 vulnerability tags |
| IaC Violation Detection (github.com/ManassehV2/IaC_Violation_Detection) | Real Terraform files from GitHub | train / eval / gold splits | rule IDs reported by tfsec and Terrascan |
| Challenge set (this project) | 40 hand-written IAM policies | 20 safe, 20 risky | same labels |
| Real IAM policies (this project) | IAM policies extracted from the real Terraform files above | see Results > Real data | does the tfsec wildcard rule (AVD-AWS-0057) fire |

### Steps taken to keep the comparison fair
1. **Statement names removed.** They reveal the label, so every model sees policies without them.
2. **Statement order normalised.** Injected statements were always last.
3. **Duplicate-safe split.** Identical policies ({stats.get('n_records', 1000) - stats.get('unique_policies', 965)} duplicates) always stay in the same split.
4. **Same test rows and same metric code for every system**, plus 5-fold cross-validation.
5. **Rules were frozen before** the challenge set was written; thresholds are tuned on validation data only.

### The detectors
- **Expert rules**: 11 deterministic checks written from IAM security practice. No training.
- **XGBoost**: 39 engineered features computed from the policy (counts of wildcards, conditions, risky actions ...).
- **TF-IDF + logistic regression**: bag of policy tokens.
- **CodeBERT** (fine-tuned on a Colab GPU): one multi-task head, verdict + tags.
- **Qwen2.5-Coder + LoRA** (Colab GPU): generates the audit as JSON; compared with the same model before fine-tuning.
- **Hybrid**: a policy is flagged if either the rules or XGBoost flag it.

### Limits to state openly
- The IAM dataset is **synthetic and template-based**. High scores show a model learned the generator, not that it would catch real incidents. The challenge set is the evidence for that gap.
- About 13 misconfigured policies **look identical to compliant ones** (the injected flaw changed nothing visible), so no detector can reach 100%.
- The test split has {stats.get('splits', {}).get('test', {}).get('misconfigured', 45)} misconfigured policies; confidence intervals are wide.
- **Terraform labels were produced by rule-based scanners**, so a model can at best imitate them; it cannot be shown to be better than them on this data.
- The Terraform rule engine reads text without resolving variables or modules; CodeBERT truncates long files to 512 tokens.
- The challenge set is small and was written by the same person who wrote the rules.
- The real-policy labels come from a scanner, apply to whole files, and are only used where they can be
  attributed to one policy (clean files, or flagged files with a single policy). Flagged files with several
  policies are dropped, which biases the data towards simple files.
- Real policies contain unresolved Terraform references (`REF`); the scanner may treat these differently
  from a human.
""")


PAGES = {"Overview": page_overview, "IAM policy scanner": page_iam, "Real IAM scanner": page_real_iam,
         "Terraform scanner": page_terraform, "Results: models vs rules": page_results,
         "Method and limits": page_method}
with st.sidebar:
    st.markdown("## CloudGuard AI")
    choice = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("Gen AI course project. Detects risky AWS IAM policies and Terraform "
               "configurations with ML and compares the models against security rules.")
PAGES[choice]()
