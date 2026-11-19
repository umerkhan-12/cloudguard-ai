"""Loading of the Terraform violation dataset (tf_code -> violated rule IDs).

Labels in this dataset were produced by static scanners (tfsec/Trivy ``AVD-AWS-*``
and Terrascan ``AC_AWS_*``).  So here a rule-based scanner is the *teacher* and
the ML model is a student that tries to reproduce its findings from raw text.
"""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def _parse_labels(x) -> list[str]:
    if isinstance(x, (list, tuple, set)):
        return [str(v) for v in x]
    if not isinstance(x, str) or not x.strip() or x.strip() == "[]":
        return []
    try:
        v = ast.literal_eval(x.strip())
        return [str(u) for u in v] if isinstance(v, (list, tuple, set)) else [str(v)]
    except (ValueError, SyntaxError):
        return [t.strip(" '\"[]") for t in x.split(",") if t.strip(" '\"[]")]


def load_csv(path: Path, max_rows: int | None = None, seed: int = C.SEED) -> pd.DataFrame:
    """DataFrame with columns ``tf_code`` (str) and ``rules`` (list[str])."""
    try:
        df = pd.read_csv(path)
    except pd.errors.ParserError:
        df = pd.read_csv(path, engine="python", on_bad_lines="skip")
    label_col = "violated_rules" if "violated_rules" in df.columns else "labels"
    df = df[df["tf_code"].notna()].copy()
    df["tf_code"] = df["tf_code"].astype(str)
    df = df[df["tf_code"].str.strip().str.len() > 0]
    df["rules"] = df[label_col].apply(_parse_labels)
    df = df[["tf_code", "rules"]].drop_duplicates("tf_code").reset_index(drop=True)
    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=seed).reset_index(drop=True)
    return df


def top_rules(df: pd.DataFrame, k: int = C.TF_TOP_K) -> list[str]:
    counts = Counter(r for rs in df["rules"] for r in rs)
    return [r for r, _ in counts.most_common(k)]


def label_matrix(df: pd.DataFrame, rules: list[str]) -> np.ndarray:
    """[n, 1 + len(rules)]: column 0 = any violation, then one column per rule."""
    idx = {r: i + 1 for i, r in enumerate(rules)}
    y = np.zeros((len(df), len(rules) + 1), dtype=np.int64)
    for n, rs in enumerate(df["rules"]):
        y[n, 0] = int(len(rs) > 0)
        for r in rs:
            if r in idx:
                y[n, idx[r]] = 1
    return y


def load_task(max_train: int | None = None) -> dict:
    """Train/val/test frames.

    * test  = the published gold set (always).
    * With the full train split present: train = aws_train, val = aws_eval.
    * Otherwise (quick local run): aws_eval is split 85/15 into train/val.
    Any training or validation snippet that also occurs in the gold set is
    dropped, so the test set stays unseen.
    """
    gold = load_csv(C.TF_GOLD)
    gold_codes = set(gold["tf_code"])
    if C.TF_TRAIN.exists() and C.TF_TRAIN.stat().st_size > 10_000:
        train = load_csv(C.TF_TRAIN)
        val = load_csv(C.TF_EVAL)
        source = "aws_train.csv (published train split)"
    else:
        ev = load_csv(C.TF_EVAL).sample(frac=1.0, random_state=C.SEED).reset_index(drop=True)
        cut = int(len(ev) * 0.85)
        train, val = ev.iloc[:cut].reset_index(drop=True), ev.iloc[cut:].reset_index(drop=True)
        source = "aws_eval.csv split 85/15 (quick run without the 100 MB train split)"
    val = val[~val["tf_code"].isin(set(train["tf_code"]))]
    train = train[~train["tf_code"].isin(gold_codes)].reset_index(drop=True)
    val = val[~val["tf_code"].isin(gold_codes)].reset_index(drop=True)
    rules = top_rules(train)            # label space from ALL training rows, before any cap,
    if max_train and len(train) > max_train:        # so every model learns the same rule IDs
        train = train.sample(max_train, random_state=C.SEED).reset_index(drop=True)
        source += f", {max_train} rows sampled"
    return {"train": train, "val": val, "test": gold, "rules": rules,
            "labels": [C.TF_ANY] + rules, "train_source": source}
