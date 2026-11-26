"""Experiments on REAL IAM policies (CPU, minutes).

    python -m cloudguard.real_iam          # 1. harvest the policies (needs the Terraform CSVs)
    python -m cloudguard.train_real        # 2. rules + XGBoost + TF-IDF + synthetic->real transfer

Label: does the tfsec/Trivy wildcard rule (AVD-AWS-0057) fire on the policy?
Splits are grouped by policy *shape*, so near-identical copies never straddle
train and test.  Models trained on the synthetic dataset are applied unchanged
to the real test policies to measure how well synthetic training transfers.
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C
from . import iam_data as D
from . import iam_features as F
from . import iam_rules, real_iam
from .metrics import best_threshold, binary_metrics, save_result
from .predict import default_context
from .report import iam_result
from .specs import REAL
from .textmodel import LinearTextModel

WILDCARD_TAGS = ("full_admin", "wildcard_action", "wildcard_resource")


def _xgb(pos_weight: float, **kw):
    from xgboost import XGBClassifier
    params = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
                  colsample_bytree=0.9, tree_method="hist", random_state=C.SEED, n_jobs=2,
                  scale_pos_weight=pos_weight, eval_metric="aucpr")
    return XGBClassifier(**{**params, **kw})


def _has_ref(rec: dict) -> bool:
    return "REF" in json.dumps(rec["policy_document"])


def _subset_scores(test: list[dict], pred: np.ndarray, score) -> dict:
    """Macro-F1 on the policies without / with unresolved Terraform references."""
    out = {}
    refs = np.array([_has_ref(r) for r in test])
    y = np.array([r["label"] for r in test])
    for name, mask in (("fully_static", ~refs), ("has_references", refs)):
        if mask.sum() >= 10 and 0 < y[mask].sum() < mask.sum():
            m = binary_metrics(y[mask], pred[mask], None if score is None else np.asarray(score)[mask],
                               n_boot=200)
            out[name] = {"n": int(mask.sum()), "positives": int(y[mask].sum()),
                         "macro_f1": m["macro_f1"], "precision": m["precision"], "recall": m["recall"]}
    return out


def _record(key, system, family, test, pred, score, meta=None):
    pred = np.asarray(pred).astype(int)
    meta = {**(meta or {}), "subsets": _subset_scores(test, pred, score)}
    return iam_result(f"iamreal_{key}", system, family, test, None, pred, score,
                      np.zeros((len(test), 0)), meta=meta, spec=REAL)


def _wildcard_findings(rec: dict) -> int:
    ctx = D.record_context(rec) if rec.get("context") else default_context()
    tags = set(iam_rules.predict(rec["policy_document"], ctx)["tags"])
    return int(bool(tags & set(WILDCARD_TAGS)))


def run() -> None:
    C.ensure_dirs()
    sp = REAL.load()
    train, val, test = sp["train"], sp["val"], sp["test"]
    y_tr, y_va, y_te = (np.array([r["label"] for r in v]) for v in (train, val, test))
    print(f"== real IAM ==  train {len(train)} ({y_tr.sum()} flagged)  val {len(val)} ({y_va.sum()})"
          f"  test {len(test)} ({y_te.sum()})")
    assert y_te.sum() >= 10 and y_te.sum() < len(y_te), "test split has too few positives to score"

    # ---- rules -------------------------------------------------------------
    naive = np.array([iam_rules.naive_predict(r["policy_document"])["verdict"] for r in test])
    _record("rules_naive", "Naive rules (flag any wildcard)", "rules", test, naive, naive.astype(float),
            {"note": "flags any '*' or NotAction"})
    expert = np.array([_wildcard_findings(r) for r in test])
    _record("rules_expert", "Expert rules (wildcard checks)", "rules", test, expert,
            expert.astype(float), {"note": "our wildcard-related checks, with the read-only exemption"})

    # ---- trained on the real train split --------------------------------------
    X_tr, X_va, X_te = (F.feature_matrix(v) for v in (train, val, test))          # synthetic-compatible
    R_tr, R_va, R_te = (F.feature_matrix_real(v) for v in (train, val, test))     # + real-policy extras
    names = F.FEATURE_NAMES + F.REAL_EXTRA_NAMES
    pw = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
    xgb = _xgb(pw, early_stopping_rounds=30)
    xgb.fit(R_tr, y_tr, eval_set=[(R_va, y_va)], verbose=False)
    thr = best_threshold(y_va, xgb.predict_proba(R_va)[:, 1])
    p = xgb.predict_proba(R_te)[:, 1]
    folder = C.ARTIFACTS / REAL.folder / "xgboost"
    folder.mkdir(parents=True, exist_ok=True)
    xgb.save_model(folder / "binary.json")
    (folder / "meta.json").write_text(json.dumps({"threshold": thr, "features": names}))
    gain = xgb.get_booster().get_score(importance_type="gain")
    imp = sorted(((names[int(k[1:])], float(v)) for k, v in gain.items()), key=lambda t: -t[1])[:10]
    _record("xgboost", "XGBoost (trained on real policies)", "classical", test, p >= thr, p,
            {"threshold": thr, "n_train": len(train), "feature_importance": imp,
             "note": "39 base features + 15 wildcard-position features"})

    texts = lambda recs: [D.record_text(r) for r in recs]  # noqa: E731
    lr = LinearTextModel(["wildcard"], max_features=20_000, min_df=2)
    lr.fit(texts(train), y_tr.reshape(-1, 1))
    lr.thresholds = np.array([best_threshold(y_va, lr.predict_proba(texts(val))[:, 0])])
    lr.save(C.ARTIFACTS / REAL.folder / "tfidf_lr")
    pl = lr.predict_proba(texts(test))[:, 0]
    _record("tfidf_lr", "TF-IDF + logistic regression (trained on real policies)", "classical", test,
            pl >= lr.thresholds[0], pl, {"n_train": len(train)})

    # ---- trained on SYNTHETIC policies, applied to real ones (transfer) -----------
    ctx_text = lambda recs: [D.policy_to_text(r["policy_document"], default_context()) for r in recs]  # noqa: E731
    idx = [C.IAM_VULNS.index(t) for t in WILDCARD_TAGS]
    xs = C.ARTIFACTS / "iam" / "xgboost"
    if (xs / "binary.json").exists():
        from xgboost import XGBClassifier
        probs = []
        for t in WILDCARD_TAGS:
            m = XGBClassifier()
            m.load_model(xs / f"tag_{t}.json")
            probs.append(m.predict_proba(X_te)[:, 1])
        s = np.max(probs, axis=0)
        _record("transfer_xgboost", "XGBoost trained on SYNTHETIC policies", "classical", test, s >= 0.5, s,
                {"note": "wildcard verdict = any of the three synthetic wildcard tags >= 0.5"})
    ls = C.ARTIFACTS / "iam" / "tfidf_lr"
    if (ls / "model.json").exists():
        syn = LinearTextModel.load(ls)
        pr = syn.predict_proba(ctx_text(test))[:, 1 + np.array(idx)]
        flagged = (pr >= syn.thresholds[1 + np.array(idx)]).any(axis=1)
        _record("transfer_tfidf_lr", "TF-IDF + LR trained on SYNTHETIC policies", "classical", test,
                flagged, pr.max(axis=1), {"note": "wildcard verdict = any of the three wildcard tags"})

    # ---- grouped cross-validation over all real policies ------------------------------
    records = train + val + test
    y = np.array([r["label"] for r in records])
    groups = np.array([r["shape"] for r in records])
    X = np.vstack([R_tr, R_va, R_te])
    all_text = texts(records)
    naive_all = np.array([iam_rules.naive_predict(r["policy_document"])["verdict"] for r in records])
    expert_all = np.array([_wildcard_findings(r) for r in records])
    folds = {k: [] for k in ("Naive rules", "Expert rules", "XGBoost", "TF-IDF + LR")}
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=C.SEED)
    for tr, te in cv.split(X, y, groups):
        m = _xgb(float((y[tr] == 0).sum() / max(1, (y[tr] == 1).sum())), n_estimators=200)
        m.fit(X[tr], y[tr])
        t = LinearTextModel(["wildcard"], max_features=20_000, min_df=2).fit(
            [all_text[i] for i in tr], y[tr].reshape(-1, 1))
        preds = {"Naive rules": naive_all[te], "Expert rules": expert_all[te],
                 "XGBoost": (m.predict_proba(X[te])[:, 1] >= 0.5).astype(int),
                 "TF-IDF + LR": (t.predict_proba([all_text[i] for i in te])[:, 0] >= 0.5).astype(int)}
        for name, pred in preds.items():
            folds[name].append(binary_metrics(y[te], pred, n_boot=1))
    summary = {n: {k: {"mean": float(np.mean([m[k] for m in ms])), "std": float(np.std([m[k] for m in ms]))}
                   for k in ("macro_f1", "precision", "recall")} for n, ms in folds.items()}
    for n, v in summary.items():
        print(f"  CV {n:13s} macro-F1 {v['macro_f1']['mean']:.3f} +/- {v['macro_f1']['std']:.3f}")
    save_result(C.RESULTS / "iamreal_cross_validation.json", {
        "key": "iamreal_cross_validation", "task": "iam_real", "family": "cv", "folds": 5,
        "description": "5-fold cross-validation over all real policies, grouped by policy shape.",
        "n": len(records), "systems": summary})


if __name__ == "__main__":
    run()
