"""Builders for the result files in ``results/`` (one JSON per system).

Every system - rules, XGBoost, CodeBERT, the LoRA-tuned LLM - is scored by the
same functions on the same test rows, so the numbers are directly comparable.
"""
from __future__ import annotations

import numpy as np

from . import config as C
from .metrics import binary_metrics, multilabel_metrics, save_result


def iam_result(key: str, system: str, family: str, test: list[dict], ood: list[dict] | None,
               pred_te, score_te, tags_te, pred_ood=None, score_ood=None, tag_scores=None,
               meta: dict | None = None, spec=None, save: bool = True) -> dict:
    """Score one IAM system.  ``tags_te`` is an [n, len(tags)] 0/1 matrix (spec.tags order).

    ``spec`` (see ``specs.py``) says which dataset this is; the default is the synthetic one.
    ``save=False`` returns the result without writing it (used for per-seed runs).
    """
    from . import specs
    spec = spec or specs.SYNTHETIC
    tags = list(spec.tags)
    y_te = np.array([r["label"] for r in test])
    res = {
        "key": key, "task": spec.name, "system": system, "family": family,
        "binary": {"test": binary_metrics(y_te, pred_te, score_te)},
        "test_predictions": {
            r["profile_id"]: {"verdict": int(v), "score": None if score_te is None else round(float(s), 4),
                              "tags": [t for t, on in zip(tags, row) if on]}
            for r, v, s, row in zip(test, pred_te, score_te if score_te is not None else pred_te,
                                    np.asarray(tags_te).reshape(len(test), -1) if tags else
                                    [[] for _ in test])},
        "meta": meta or {},
    }
    if tags:
        Y_te = np.array([[int(v in (r.get("vulnerabilities") or [])) for v in tags] for r in test])
        res["multilabel"] = {"test": multilabel_metrics(Y_te, np.asarray(tags_te).astype(int), tags,
                                                        tag_scores)}
    if ood is not None and pred_ood is not None and len(ood):
        y_ood = np.array([r["label"] for r in ood])
        res["binary"]["ood"] = binary_metrics(y_ood, pred_ood, score_ood)
        res["ood_predictions"] = {r["profile_id"]: {"verdict": int(v)} for r, v in zip(ood, pred_ood)}
    if save:
        save_result(C.RESULTS / f"{key}.json", res)
    return res


def tf_result(key: str, system: str, family: str, Y_te: np.ndarray, pred: np.ndarray,
              score: np.ndarray | None, rules: list[str], common: list[str],
              meta: dict | None = None, save: bool = True) -> dict:
    """Score one Terraform system.  Column 0 = any violation, then one column per rule.

    ``common`` = rules that both the learned models and the hand-written rule
    engine cover; ``test_common_rules`` is the like-for-like comparison.
    """
    idx = [1 + rules.index(r) for r in common]
    res = {
        "key": key, "task": "terraform", "system": system, "family": family,
        "binary": {"test": binary_metrics(Y_te[:, 0], pred[:, 0],
                                          None if score is None else score[:, 0])},
        "multilabel": {
            "test": multilabel_metrics(Y_te[:, 1:], pred[:, 1:], rules,
                                       None if score is None else score[:, 1:]),
            "test_common_rules": multilabel_metrics(Y_te[:, idx], pred[:, idx], common,
                                                    None if score is None else score[:, idx]),
        },
        "meta": {**(meta or {}), "n_labels": len(rules), "n_common_rules": len(common)},
    }
    if save:
        save_result(C.RESULTS / f"{key}.json", res)
    return res
