"""Inference API used by the GUI: one call scans an input with every system available.

Models are loaded lazily and only if their files exist, so the app works with
just the rules, and gains each model as it is trained.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

from . import config as C
from . import iam_features as F
from . import iam_rules, tf_rules
from .iam_data import policy_to_text, statements
from .textmodel import LinearTextModel

FEATURE_LABELS = {
    "res_exact_star": "Resource exactly '*'",
    "res_wild_region_or_account": "wildcard in the ARN's region/account",
    "res_wild_final_segment_only": "wildcard only in the ARN's last segment",
    "res_wild_other": "other wildcard in a resource",
    "act_exact_star": "Action exactly '*'",
    "act_service_star": "service:* action",
    "act_partial_wildcard": "partial wildcard action (e.g. s3:Get*)",
    "act_readonly_wildcard": "read-only wildcard action (e.g. Describe*)",
    "star_res_with_readonly_actions": "'*' resource with read-only actions",
    "star_res_with_write_actions": "'*' resource with write actions",
    "ref_in_actions": "unresolved Terraform reference in actions",
    "ref_in_resources": "unresolved Terraform reference in resources",
    "frac_statements_with_wildcard": "share of statements with a wildcard",
    "n_distinct_services": "number of AWS services used",
    "all_actions_readonly": "every action is read-only",
    "allow_action_star": "Allow with Action '*'",
    "allow_service_wildcards": "service:* wildcards in Allow",
    "allow_resource_star": "Allow statements on Resource '*'",
    "allow_resource_star_non_list": "non-read-only Allow on Resource '*'",
    "full_admin": "Action '*' on Resource '*'",
    "public_principal": "Principal '*'",
    "public_principal_unconditioned": "Principal '*' with no condition",
    "cross_account_principal": "cross-account principal",
    "cross_account_no_externalid": "cross-account trust without ExternalId",
    "passrole_on_star": "iam:PassRole on '*'",
    "privesc_actions": "privilege-escalation actions",
    "strong_privesc_actions": "IAM policy/credential write actions",
    "privesc_on_star": "privilege-escalation actions on '*'",
    "notaction_allow": "Allow with NotAction",
    "s3_put_without_sse": "s3:PutObject without encryption condition",
    "destructive_without_mfa": "destructive actions without MFA",
    "write_without_condition": "write statements with no condition",
    "action_resource_service_mismatch": "action service differs from resource service",
    "prod_write_without_mfa": "prod write access without MFA",
    "prod_no_conditions": "prod policy with no conditions",
    "n_conditions": "number of conditions",
    "frac_allow_with_condition": "share of Allow statements with a condition",
    "n_statements": "number of statements",
    "total_actions": "number of actions",
    "max_actions_per_stmt": "largest action list",
}


def default_context() -> dict:
    return {"entity_type": "role", "environment": "dev", "mfa_enabled": True,
            "access_key_age_days": 90, "last_used_days": 30, "policy_type": "managed",
            "account_id": ""}


# ------------------------------------------------------------------ loaders
@lru_cache(maxsize=1)
def _iam_xgb():
    folder = C.ARTIFACTS / "iam" / "xgboost"
    if not (folder / "binary.json").exists():
        return None
    try:
        from xgboost import XGBClassifier
    except ImportError:
        return None
    meta = json.loads((folder / "meta.json").read_text())
    binary = XGBClassifier()
    binary.load_model(folder / "binary.json")
    tags = {}
    for t in meta["tags"]:
        m = XGBClassifier()
        m.load_model(folder / f"tag_{t}.json")
        tags[t] = m
    return {"binary": binary, "tags": tags, "threshold": meta["threshold"]}


@lru_cache(maxsize=4)
def _text_model(task: str):
    folder = C.ARTIFACTS / task / "tfidf_lr"
    return LinearTextModel.load(folder) if (folder / "model.json").exists() else None


@lru_cache(maxsize=4)
def _encoder(task: str, tag: str = "codebert"):
    folder = C.ARTIFACTS / task / tag
    if not (folder / "cloudguard.json").exists():
        return None
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    meta = json.loads((folder / "cloudguard.json").read_text())
    tok = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder)
    model.eval()
    return {"tok": tok, "model": model, "meta": meta, "torch": torch}


def available() -> dict:
    """Which trained models exist on disk (cheap check, loads nothing)."""
    a = C.ARTIFACTS
    return {
        "iam_xgboost": (a / "iam" / "xgboost" / "binary.json").exists(),
        "iam_tfidf": (a / "iam" / "tfidf_lr" / "model.json").exists(),
        "iam_codebert": (a / "iam" / "codebert" / "cloudguard.json").exists(),
        "iam_llm_lora": (a / "iam" / "llm_lora" / "cloudguard.json").exists(),
        "tf_tfidf": (a / "terraform" / "tfidf_lr" / "model.json").exists(),
        "tf_codebert": (a / "terraform" / "codebert" / "cloudguard.json").exists(),
    }


def _encode_predict(enc: dict, text: str) -> np.ndarray:
    torch = enc["torch"]
    batch = enc["tok"]([text], truncation=True, max_length=enc["meta"]["max_len"],
                       return_tensors="pt")
    with torch.no_grad():
        return torch.sigmoid(enc["model"](**batch).logits)[0].numpy()


# --------------------------------------------------------------------- IAM
def scan_iam(policy: dict, context: dict | None = None, use_codebert: bool = True) -> dict:
    context = {**default_context(), **(context or {})}
    out: dict = {"statements": len(statements(policy))}

    out["rules"] = iam_rules.predict(policy, context)
    out["naive"] = iam_rules.naive_predict(policy, context)

    xgb = _iam_xgb()
    if xgb:
        x = F.feature_vector(policy, context).reshape(1, -1)
        p = float(xgb["binary"].predict_proba(x)[0, 1])
        tag_p = {t: float(m.predict_proba(x)[0, 1]) for t, m in xgb["tags"].items()}
        import xgboost as xgblib
        contrib = xgb["binary"].get_booster().predict(
            xgblib.DMatrix(x, feature_names=None), pred_contribs=True)[0][:-1]
        top = sorted(zip(F.FEATURE_NAMES, contrib, x[0]), key=lambda t: -abs(t[1]))[:6]
        out["xgboost"] = {
            "verdict": int(p >= xgb["threshold"]), "score": p, "threshold": xgb["threshold"],
            "tags": sorted(t for t, v in tag_p.items() if v >= 0.5), "tag_scores": tag_p,
            "why": [{"feature": FEATURE_LABELS.get(n, n.replace("_", " ")), "value": float(v),
                     "effect": float(c)} for n, c, v in top if abs(c) > 1e-4],
        }

    text = policy_to_text(policy, context)
    lr = _text_model("iam")
    if lr:
        p = lr.predict_proba([text])[0]
        out["tfidf"] = {
            "verdict": int(p[0] >= lr.thresholds[0]), "score": float(p[0]),
            "tags": [t for t, v, th in zip(lr.labels[1:], p[1:], lr.thresholds[1:]) if v >= th],
            "why": [{"token": t, "effect": e} for t, e in lr.explain(text, lr.labels[0])],
        }

    if use_codebert:
        enc = _encoder("iam")
        if enc:
            p = _encode_predict(enc, text)
            th = enc["meta"]["thresholds"]
            out["codebert"] = {
                "verdict": int(p[0] >= th[0]), "score": float(p[0]),
                "tags": [t for t, v, h in zip(enc["meta"]["labels"][1:], p[1:], th[1:]) if v >= h],
            }

    votes = [out[k]["verdict"] for k in ("rules", "xgboost", "tfidf", "codebert") if k in out]
    out["agreement"] = {"flagged_by": int(sum(votes)), "systems": len(votes),
                        "unanimous": len(set(votes)) == 1}
    return out


# --------------------------------------------------------------- Terraform
def scan_terraform(code: str, use_codebert: bool = True, top_k: int = 8) -> dict:
    out: dict = {"rules": tf_rules.predict(code),
                 "resources": [b.address for b in tf_rules.parse_blocks(code) if b.kind == "resource"]}

    def pack(labels, p, th):
        ranked = sorted(((l, float(v), float(h)) for l, v, h in zip(labels[1:], p[1:], th[1:])),
                        key=lambda t: -t[1])
        return {"verdict": int(p[0] >= th[0]), "score": float(p[0]),
                "rules": sorted(l for l, v, h in ranked if v >= h),
                "ranked": [{"rule": l, "title": C.rule_title(l), "score": v, "flagged": v >= h}
                           for l, v, h in ranked[:top_k]]}

    lr = _text_model("terraform")
    if lr:
        out["tfidf"] = pack(lr.labels, lr.predict_proba([code])[0], lr.thresholds)
    if use_codebert:
        enc = _encoder("terraform")
        if enc:
            out["codebert"] = pack(enc["meta"]["labels"], _encode_predict(enc, code),
                                   enc["meta"]["thresholds"])
    votes = [out[k]["verdict"] for k in ("rules", "tfidf", "codebert") if k in out]
    out["agreement"] = {"flagged_by": int(sum(votes)), "systems": len(votes),
                        "unanimous": len(set(votes)) == 1}
    return out


# ------------------------------------------------------------- real policies
REAL_WILDCARD_TAGS = ("full_admin", "wildcard_action", "wildcard_resource")


@lru_cache(maxsize=1)
def _real_xgb():
    folder = C.ARTIFACTS / "iam_real" / "xgboost"
    if not (folder / "binary.json").exists():
        return None
    try:
        from xgboost import XGBClassifier
    except ImportError:
        return None
    meta = json.loads((folder / "meta.json").read_text())
    model = XGBClassifier()
    model.load_model(folder / "binary.json")
    return {"model": model, "threshold": meta["threshold"], "features": meta["features"]}


def scan_real(policy: dict) -> dict:
    """Scan one real IAM policy with the wildcard-focused detectors trained on real data."""
    ctx = default_context()
    res = iam_rules.predict(policy, ctx)
    wild = [f for f in res["findings"] if f["tag"] in REAL_WILDCARD_TAGS]
    out: dict = {"rules": {"verdict": int(bool(wild)), "findings": wild},
                 "naive": iam_rules.naive_predict(policy, ctx)}
    xgb = _real_xgb()
    if xgb:
        import xgboost as xgblib
        x = np.concatenate([F.feature_vector(policy, ctx),
                            np.asarray(F.extract_real_extra(policy), dtype=np.float32)]).reshape(1, -1)
        p = float(xgb["model"].predict_proba(x)[0, 1])
        contrib = xgb["model"].get_booster().predict(xgblib.DMatrix(x), pred_contribs=True)[0][:-1]
        top = sorted(zip(xgb["features"], contrib, x[0]), key=lambda t: -abs(t[1]))[:6]
        out["xgboost"] = {
            "verdict": int(p >= xgb["threshold"]), "score": p,
            "why": [{"feature": FEATURE_LABELS.get(n, n.replace("_", " ")), "value": float(v),
                     "effect": float(c)} for n, c, v in top if abs(c) > 1e-4]}
    lr = _text_model("iam_real")
    if lr:
        text = policy_to_text(policy, None)
        p = lr.predict_proba([text])[0]
        out["tfidf"] = {"verdict": int(p[0] >= lr.thresholds[0]), "score": float(p[0]),
                        "why": [{"token": t, "effect": e} for t, e in lr.explain(text, lr.labels[0])]}
    votes = [out[k]["verdict"] for k in ("rules", "xgboost", "tfidf") if k in out]
    out["agreement"] = {"flagged_by": int(sum(votes)), "systems": len(votes),
                        "unanimous": len(set(votes)) == 1}
    return out
