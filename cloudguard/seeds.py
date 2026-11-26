"""Per-seed results -> one aggregated result (mean over seeds, with spread).

Trainers write each run to ``results/seeds/<key>_s<seed>.json``.  ``aggregate(key)``
writes ``results/<key>.json`` in the same format as a single run, so the GUI and
the README builders need no special case, plus ``*_std`` fields and the list of
per-seed scores.
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from . import config as C
from .metrics import save_result

SEED_DIR = C.RESULTS / "seeds"
_SCALARS = ("precision", "recall", "f1", "macro_f1", "accuracy", "pr_auc", "roc_auc")
_ML_SCALARS = ("micro_f1", "macro_f1", "macro_precision", "macro_recall", "exact_match", "macro_pr_auc")


def seed_path(key: str, seed: int):
    return SEED_DIR / f"{key}_s{seed}.json"


def _mean_std(vals):
    vals = [v for v in vals if v is not None]
    return (float(np.mean(vals)), float(np.std(vals))) if vals else (None, None)


def _agg_binary(runs: list[dict]) -> dict:
    out = dict(runs[0])
    for k in _SCALARS:
        m, s = _mean_std([r.get(k) for r in runs])
        if m is not None:
            out[k] = m
            out[f"{k}_std"] = s
    cm = {c: float(np.mean([r["confusion"][c] for r in runs])) for c in ("tn", "fp", "fn", "tp")}
    out["confusion"] = {c: int(round(v)) for c, v in cm.items()}
    out["confusion_mean"] = cm
    m, s = _mean_std([r["macro_f1"] for r in runs])
    if len(runs) > 1:
        out["macro_f1_ci95"] = [m - s, m + s]        # shown as mean +/- std over seeds
    # a single run keeps its own 95% bootstrap interval
    out["macro_f1_per_seed"] = [r["macro_f1"] for r in runs]
    out.pop("pr_curve", None) if any("pr_curve" not in r for r in runs) else None
    return out


def _agg_multilabel(runs: list[dict]) -> dict:
    out = dict(runs[0])
    for k in _ML_SCALARS:
        m, s = _mean_std([r.get(k) for r in runs])
        if m is not None:
            out[k] = m
            out[f"{k}_std"] = s
    per = {}
    for lab in runs[0]["per_label"]:
        per[lab] = {k: float(np.mean([r["per_label"][lab][k] for r in runs]))
                    for k in ("precision", "recall", "f1")}
        per[lab]["f1_std"] = float(np.std([r["per_label"][lab]["f1"] for r in runs]))
        per[lab]["support"] = runs[0]["per_label"][lab]["support"]
    out["per_label"] = per
    return out


def aggregate(key: str, delete_seeds: bool = False) -> dict | None:
    files = sorted(SEED_DIR.glob(f"{key}_s*.json"))
    if not files:
        return None
    runs = [json.loads(f.read_text()) for f in files]
    res = dict(runs[0])
    res["binary"] = {split: _agg_binary([r["binary"][split] for r in runs if split in r["binary"]])
                     for split in runs[0]["binary"]}
    if "multilabel" in runs[0]:
        res["multilabel"] = {split: _agg_multilabel([r["multilabel"][split] for r in runs])
                             for split in runs[0]["multilabel"]}
    # predictions: majority vote / mean score across seeds
    for field in ("test_predictions", "ood_predictions"):
        if field in runs[0]:
            merged = {}
            for pid in runs[0][field]:
                ps = [r[field][pid] for r in runs if pid in r[field]]
                votes = sum(p["verdict"] for p in ps)
                item = {"verdict": int(votes * 2 >= len(ps))}
                scores = [p.get("score") for p in ps if p.get("score") is not None]
                if scores:
                    item["score"] = round(float(np.mean(scores)), 4)
                tag_votes = Counter(t for p in ps for t in p.get("tags", []))
                if "tags" in ps[0]:
                    item["tags"] = sorted(t for t, c in tag_votes.items() if c * 2 >= len(ps))
                merged[pid] = item
            res[field] = merged
    res["meta"] = {**runs[0].get("meta", {}), "n_seeds": len(runs),
                   "seeds": [int(f.stem.rsplit("_s", 1)[1]) for f in files],
                   "train_seconds_total": float(sum(r.get("meta", {}).get("train_seconds", 0) for r in runs)),
                   "ci_kind": "mean +/- std over seeds" if len(runs) > 1 else "95% bootstrap interval"}
    res["meta"].pop("history", None) if len(runs) > 1 and False else None
    save_result(C.RESULTS / f"{key}.json", res)
    return res


def aggregate_all() -> list[str]:
    keys = sorted({f.stem.rsplit("_s", 1)[0] for f in SEED_DIR.glob("*_s*.json")}) if SEED_DIR.exists() else []
    for k in keys:
        aggregate(k)
    return keys


if __name__ == "__main__":
    print("aggregated:", aggregate_all())
