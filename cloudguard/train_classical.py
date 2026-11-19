"""Rules + classical ML experiments (run in seconds, CPU only).

    python -m cloudguard.train_classical --task all
    python -m cloudguard.train_classical --task iam
    python -m cloudguard.train_classical --task terraform

Writes models to ``artifacts/`` and one JSON per system to ``results/``.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C
from . import iam_data as D
from . import iam_features as F
from . import iam_rules, tf_data, tf_rules
from .metrics import best_threshold, binary_metrics, save_result
from .report import iam_result, tf_result
from .textmodel import LinearTextModel

XGB_PARAMS = dict(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.9,
                  colsample_bytree=0.9, min_child_weight=1, reg_lambda=1.0,
                  tree_method="hist", random_state=C.SEED, n_jobs=2)


def _xgb(pos_weight: float, **kw):
    from xgboost import XGBClassifier
    return XGBClassifier(**{**XGB_PARAMS, "scale_pos_weight": pos_weight,
                            "eval_metric": "aucpr", **kw})


# =============================================================================
# IAM
# =============================================================================
def run_iam() -> None:
    C.ensure_dirs()
    print("== IAM policies ==")
    records = D.load_records()
    sp = D.load_splits(records)
    train, val, test, ood = sp["train"], sp["val"], sp["test"], D.load_ood()
    print(f"  train {len(train)}  val {len(val)}  test {len(test)}  challenge {len(ood)}")

    lab = {k: D.label_matrix(v) for k, v in (("train", train), ("val", val), ("test", test),
                                              ("ood", ood))}
    y_tr, y_va, y_te, y_ood = (lab[k][:, 0] for k in ("train", "val", "test", "ood"))
    Y_tr, Y_va, Y_te = (lab[k][:, 1:] for k in ("train", "val", "test"))

    # ---- dataset facts used in the report ---------------------------------
    injected = {"AdminAccess", "PublicRead", "PassAnyRole", "IamManage", "DeleteNoMFA",
                "PutNoEncryption", "TrustExternalAccount", "AllowAllExceptIam"}

    def sid_leak(r):
        return any(s.get("Sid") in injected or str(s.get("Sid", "")).startswith("Wide")
                   for s in D.statements(r["policy_document"]))

    pos = [r for r in records if r["label"] == 1]
    save_result(C.RESULTS / "iam_dataset_stats.json", {
        "key": "iam_dataset_stats", "task": "iam", "family": "stats",
        "n_records": len(records), "n_misconfigured": len(pos),
        "splits": {k: {"n": len(v), "misconfigured": int(sum(r["label"] for r in v))}
                   for k, v in sp.items()},
        "unique_policies": len({D.policy_hash(r["policy_document"]) for r in records}),
        "positives_with_revealing_sid": sum(map(sid_leak, pos)),
        "negatives_with_revealing_sid": sum(sid_leak(r) for r in records if r["label"] == 0),
        "tag_counts": {t: int(D.label_matrix(records)[:, i + 1].sum())
                       for i, t in enumerate(C.IAM_VULNS)},
    })

    # ---- 1. rules ---------------------------------------------------------
    def rules_on(recs, fn):
        return [fn(r["policy_document"], D.record_context(r)) for r in recs]

    def tag_rows(preds):
        return np.array([[int(t in p.get("tags", [])) for t in C.IAM_VULNS] for p in preds])

    r_te, r_ood = rules_on(test, iam_rules.predict), rules_on(ood, iam_rules.predict)
    rule_v_te = np.array([p["verdict"] for p in r_te])
    rule_s_te = np.array([p["score"] for p in r_te])
    rule_t_te = tag_rows(r_te)
    rule_v_ood = np.array([p["verdict"] for p in r_ood])
    rule_s_ood = np.array([p["score"] for p in r_ood])
    iam_result("iam_rules_expert", "Expert rules (11 checks)", "rules", test, ood, rule_v_te, rule_s_te, rule_t_te, rule_v_ood, rule_s_ood,
                meta={"note": "Hand-written checks; no training."})

    n_te, n_ood = rules_on(test, iam_rules.naive_predict), rules_on(ood, iam_rules.naive_predict)
    iam_result("iam_rules_naive", "Naive rules (wildcard match)", "rules", test, ood, [p["verdict"] for p in n_te], [p["score"] for p in n_te],
                np.zeros_like(Y_te), [p["verdict"] for p in n_ood], [p["score"] for p in n_ood],
                meta={"note": "Flags any '*' or NotAction; no tag output."})

    # ---- 2. XGBoost on engineered features --------------------------------
    X_tr, X_va, X_te, X_ood = (F.feature_matrix(v) for v in (train, val, test, ood))
    pw = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
    t0 = time.time()
    xgb = _xgb(pw, early_stopping_rounds=40)
    xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    thr = best_threshold(y_va, xgb.predict_proba(X_va)[:, 1])
    p_te, p_ood = xgb.predict_proba(X_te)[:, 1], xgb.predict_proba(X_ood)[:, 1]

    tag_models, tag_p_te = [], np.zeros(Y_te.shape, dtype=float)
    for j, tag in enumerate(C.IAM_VULNS):
        n_pos = int(Y_tr[:, j].sum())
        m = _xgb((len(Y_tr) - n_pos) / max(1, n_pos), n_estimators=200)
        m.fit(X_tr, Y_tr[:, j])
        tag_models.append(m)
        tag_p_te[:, j] = m.predict_proba(X_te)[:, 1]
    train_s = time.time() - t0

    out = C.ARTIFACTS / "iam" / "xgboost"
    out.mkdir(parents=True, exist_ok=True)
    xgb.save_model(out / "binary.json")
    for tag, m in zip(C.IAM_VULNS, tag_models):
        m.save_model(out / f"tag_{tag}.json")
    (out / "meta.json").write_text(json.dumps({"threshold": thr, "features": F.FEATURE_NAMES,
                                               "tags": C.IAM_VULNS}))
    gain = xgb.get_booster().get_score(importance_type="gain")
    importance = sorted(((F.FEATURE_NAMES[int(k[1:])], float(v)) for k, v in gain.items()),
                        key=lambda t: -t[1])[:12]
    xgb_v_te, xgb_v_ood = (p_te >= thr).astype(int), (p_ood >= thr).astype(int)
    xgb_t_te = (tag_p_te >= 0.5).astype(int)
    iam_result("iam_xgboost", "XGBoost (engineered features)", "classical", test, ood, xgb_v_te, p_te, xgb_t_te, xgb_v_ood, p_ood, tag_p_te,
                meta={"threshold": thr, "n_features": len(F.FEATURE_NAMES),
                      "best_iteration": int(getattr(xgb, "best_iteration", 0) or 0),
                      "train_seconds": round(train_s, 1), "feature_importance": importance})

    # ---- 3. TF-IDF + logistic regression on policy text --------------------
    def texts(recs, keep_sid=False):
        return [D.record_text(r, keep_sid) for r in recs]

    t0 = time.time()
    lr = LinearTextModel(C.IAM_LABELS, max_features=20_000, min_df=1).fit(texts(train), lab["train"])
    pv = lr.predict_proba(texts(val))
    lr.thresholds = np.array([best_threshold(lab["val"][:, j], pv[:, j])
                              for j in range(len(C.IAM_LABELS))])
    lr.save(C.ARTIFACTS / "iam" / "tfidf_lr")
    pt, po = lr.predict_proba(texts(test)), lr.predict_proba(texts(ood))
    iam_result("iam_tfidf_lr", "TF-IDF + logistic regression (policy text)", "classical", test, ood, (pt[:, 0] >= lr.thresholds[0]).astype(int), pt[:, 0],
                (pt[:, 1:] >= lr.thresholds[1:]).astype(int),
                (po[:, 0] >= lr.thresholds[0]).astype(int), po[:, 0], pt[:, 1:],
                meta={"train_seconds": round(time.time() - t0, 1),
                      "vocabulary": len(lr.vec.vocabulary_)})

    # ---- 4. hybrid: rules OR XGBoost ---------------------------------------
    iam_result("iam_hybrid", "Hybrid (expert rules + XGBoost)", "hybrid", test, ood, np.maximum(rule_v_te, xgb_v_te), np.maximum(rule_s_te, p_te),
                np.maximum(rule_t_te, xgb_t_te), np.maximum(rule_v_ood, xgb_v_ood),
                np.maximum(rule_s_ood, p_ood),
                meta={"note": "Flagged if either the rules or XGBoost flag it."})

    # ---- 5. leakage experiment: what happens if Sids are kept --------------
    leak = LinearTextModel(["misconfigured"], max_features=20_000, min_df=1).fit(
        texts(train, True), lab["train"][:, :1])
    with_sid = leak.predict_proba(texts(test, True))[:, 0]
    without = leak.predict_proba(texts(test, False))[:, 0]
    def sids(recs):                       # statement names only, digits removed
        return [" ".join("".join(ch for ch in str(s.get("Sid", "")) if not ch.isdigit())
                         for s in D.statements(r["policy_document"])) for r in recs]

    names = LinearTextModel(["misconfigured"], max_features=5_000, min_df=1, ngram_range=(1, 1)).fit(
        sids(train), lab["train"][:, :1])
    names_only = names.predict_proba(sids(test))[:, 0]
    save_result(C.RESULTS / "iam_leakage.json", {
        "key": "iam_leakage", "task": "iam", "family": "ablation",
        "description": "Same TF-IDF model, trained with statement names (Sid) left in.",
        "names_only_model": binary_metrics(y_te, names_only >= 0.5, names_only),
        "trained_with_sid_tested_with_sid": binary_metrics(y_te, with_sid >= 0.5, with_sid),
        "trained_with_sid_tested_without_sid": binary_metrics(y_te, without >= 0.5, without),
        "clean_model_no_sid": binary_metrics(y_te, pt[:, 0] >= lr.thresholds[0], pt[:, 0]),
        "top_leaky_tokens": [t for t, _ in sorted(
            zip(leak.vec.get_feature_names_out(), leak.coef[0]), key=lambda z: -z[1])[:12]],
    })

    # ---- 6. 5-fold grouped cross-validation (robustness of the comparison) --
    all_y = np.array([r["label"] for r in records])
    groups = np.array([D.policy_hash(r["policy_document"]) for r in records])
    X_all = F.feature_matrix(records)
    all_text = texts(records)
    rule_all = np.array([p["verdict"] for p in rules_on(records, iam_rules.predict)])
    naive_all = np.array([p["verdict"] for p in rules_on(records, iam_rules.naive_predict)])
    n_trees = max(60, int(getattr(xgb, "best_iteration", 0) or 0) + 1)
    folds: dict[str, list[dict]] = {k: [] for k in ("Naive rules", "Expert rules", "XGBoost",
                                                    "TF-IDF + LR", "Hybrid")}
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=C.SEED)
    for tr, te in cv.split(X_all, all_y, groups):
        m = _xgb(float((all_y[tr] == 0).sum() / (all_y[tr] == 1).sum()), n_estimators=n_trees)
        m.fit(X_all[tr], all_y[tr])
        xp = (m.predict_proba(X_all[te])[:, 1] >= 0.5).astype(int)
        t = LinearTextModel(["misconfigured"], max_features=20_000, min_df=1).fit(
            [all_text[i] for i in tr], all_y[tr].reshape(-1, 1))
        tp = (t.predict_proba([all_text[i] for i in te])[:, 0] >= 0.5).astype(int)
        for name, pred in (("Naive rules", naive_all[te]), ("Expert rules", rule_all[te]),
                           ("XGBoost", xp), ("TF-IDF + LR", tp),
                           ("Hybrid", np.maximum(rule_all[te], xp))):
            folds[name].append(binary_metrics(all_y[te], pred, n_boot=1))
    summary = {}
    for name, ms in folds.items():
        summary[name] = {k: {"mean": float(np.mean([m[k] for m in ms])),
                             "std": float(np.std([m[k] for m in ms]))}
                         for k in ("macro_f1", "precision", "recall", "f1")}
        print(f"  CV {name:14s} macro-F1 {summary[name]['macro_f1']['mean']:.3f}"
              f" +/- {summary[name]['macro_f1']['std']:.3f}")
    save_result(C.RESULTS / "iam_cross_validation.json", {
        "key": "iam_cross_validation", "task": "iam", "family": "cv", "folds": 5,
        "description": "5-fold stratified cross-validation, identical policies kept together.",
        "systems": summary})


# =============================================================================
# Terraform
# =============================================================================
def run_terraform(max_train: int | None = None) -> None:
    C.ensure_dirs()
    print("== Terraform ==")
    task = tf_data.load_task(max_train)
    train, val, test, labels = task["train"], task["val"], task["test"], task["labels"]
    rules = task["rules"]
    print(f"  train {len(train)}  val {len(val)}  test(gold) {len(test)}  labels {len(labels)}")
    print(f"  training data: {task['train_source']}")
    Y_tr, Y_va, Y_te = (tf_data.label_matrix(d, rules) for d in (train, val, test))
    common = [r for r in rules if r in tf_rules.IMPLEMENTED]

    (C.ARTIFACTS / "terraform").mkdir(parents=True, exist_ok=True)
    (C.ARTIFACTS / "terraform" / "labels.json").write_text(json.dumps(
        {"labels": labels, "train_source": task["train_source"], "n_train": len(train)}))

    base = {"train_source": task["train_source"], "n_train": len(train)}

    def result(key, system, family, pred, score, meta):
        return tf_result(key, system, family, Y_te, pred, score, rules, common, {**meta, **base})

    # ---- rules ------------------------------------------------------------
    t0 = time.time()
    rp = [tf_rules.predict(c) for c in test["tf_code"]]
    rule_pred = np.array([[p["verdict"]] + [int(r in p["rules"]) for r in rules] for p in rp])
    r = result("tf_rules", f"Lightweight rules ({len(tf_rules.IMPLEMENTED)} checks)", "rules",
               rule_pred, None, {"scan_seconds": round(time.time() - t0, 1),
                                 "note": "Regex/block checks; no HCL parser, no variable resolution."})
    print(f"  rules   any-violation F1 {r['binary']['test']['f1']:.3f}  "
          f"common-rule micro-F1 {r['multilabel']['test_common_rules']['micro_f1']:.3f}")

    # ---- TF-IDF + LR ------------------------------------------------------
    t0 = time.time()
    lr = LinearTextModel(labels, max_features=50_000, min_df=2, C=4.0)
    lr.fit(train["tf_code"].tolist(), Y_tr)
    pv = lr.predict_proba(val["tf_code"].tolist())
    lr.thresholds = np.array([best_threshold(Y_va[:, j], pv[:, j]) for j in range(len(labels))])
    lr.save(C.ARTIFACTS / "terraform" / "tfidf_lr")
    pt = lr.predict_proba(test["tf_code"].tolist())
    m = result("tf_tfidf_lr", "TF-IDF + logistic regression", "classical",
               (pt >= lr.thresholds).astype(int), pt,
               {"train_seconds": round(time.time() - t0, 1), "vocabulary": len(lr.vec.vocabulary_)})
    print(f"  tfidf   any-violation F1 {m['binary']['test']['f1']:.3f}  "
          f"common-rule micro-F1 {m['multilabel']['test_common_rules']['micro_f1']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=["iam", "terraform", "all"], default="all")
    ap.add_argument("--max-train", type=int, default=None,
                    help="cap on Terraform training rows (memory saver)")
    a = ap.parse_args()
    if a.task in ("iam", "all"):
        run_iam()
    if a.task in ("terraform", "all"):
        run_terraform(a.max_train)


if __name__ == "__main__":
    main()
