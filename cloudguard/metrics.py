"""Evaluation metrics shared by every system (rules, classical ML, neural)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_recall_fscore_support,
                             roc_auc_score)


def binary_metrics(y_true, y_pred, y_score=None, n_boot: int = 1000, seed: int = 0) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y_true)), "positives": int(y_true.sum()),
        "precision": float(p), "recall": float(r), "f1": float(f1),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float((y_true == y_pred).mean()),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    # bootstrap 95% confidence interval for macro-F1 (test sets here are small)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        boots.append(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0))
    out["macro_f1_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]

    if y_score is not None and len(set(y_true.tolist())) == 2:
        y_score = np.asarray(y_score, dtype=float)
        out["pr_auc"] = float(average_precision_score(y_true, y_score))
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        pr, rc, _ = precision_recall_curve(y_true, y_score)
        keep = np.unique(np.linspace(0, len(pr) - 1, min(len(pr), 60)).astype(int))
        out["pr_curve"] = {"precision": [float(x) for x in pr[keep]],
                           "recall": [float(x) for x in rc[keep]]}
    return out


def multilabel_metrics(y_true, y_pred, labels: list[str], y_score=None) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    present = sup > 0
    out = {
        "n": int(len(y_true)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "macro_precision": float(p[present].mean()) if present.any() else 0.0,
        "macro_recall": float(r[present].mean()) if present.any() else 0.0,
        "exact_match": float((y_true == y_pred).all(axis=1).mean()),
        "per_label": {
            lab: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]),
                  "support": int(sup[i])}
            for i, lab in enumerate(labels)
        },
    }
    if y_score is not None:
        y_score = np.asarray(y_score, dtype=float)
        aps = [average_precision_score(y_true[:, i], y_score[:, i])
               for i in range(len(labels)) if 0 < y_true[:, i].sum() < len(y_true)]
        out["macro_pr_auc"] = float(np.mean(aps)) if aps else None
    return out


def best_threshold(y_true, y_score, default: float = 0.5) -> float:
    """Threshold maximising F1 on a validation set."""
    y_true = np.asarray(y_true).astype(int)
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return default
    pr, rc, th = precision_recall_curve(y_true, y_score)
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-9, None)
    return float(th[int(np.argmax(f1))]) if len(th) else default


def save_result(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1))
    print(f"  saved {path.name}")


def load_results(results_dir: Path) -> dict[str, dict]:
    out = {}
    for p in sorted(Path(results_dir).glob("*.json")):
        try:
            out[p.stem] = json.loads(p.read_text())
        except json.JSONDecodeError:
            pass
    return out
