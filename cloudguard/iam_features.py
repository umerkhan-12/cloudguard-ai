"""Engineered features for IAM policies (input of the XGBoost models).

Features are computed from the policy document itself, never from ``Sid`` and
never from the dataset's own pre-flattened CSV, so the same extractor works on
any policy a user pastes into the app.
"""
from __future__ import annotations

import json

import numpy as np

from .iam_data import as_list, record_context, statements

# Actions that let an identity grant itself (or others) more permissions.
PRIV_ESC_ACTIONS = {
    "iam:createpolicyversion", "iam:setdefaultpolicyversion", "iam:putuserpolicy",
    "iam:putrolepolicy", "iam:putgrouppolicy", "iam:attachuserpolicy",
    "iam:attachrolepolicy", "iam:attachgrouppolicy", "iam:createaccesskey",
    "iam:createloginprofile", "iam:updateloginprofile", "iam:updateassumerolepolicy",
    "iam:addusertogroup", "iam:passrole", "sts:assumerole",
}
# Subset that is dangerous on its own (direct policy/credential manipulation).
STRONG_PRIV_ESC = PRIV_ESC_ACTIONS - {"iam:passrole", "sts:assumerole"}

_DESTRUCTIVE = ("delete", "terminate", "remove", "detach", "deregister", "purge")
_WRITE = _DESTRUCTIVE + ("put", "create", "update", "modify", "attach", "start", "stop",
                         "invoke", "run", "write", "set", "add")
_READ_ONLY_VERBS = ("describe", "list")


def action_verb(action: str) -> str:
    return action.split(":", 1)[-1].lower()


def action_service(action: str) -> str:
    return action.split(":", 1)[0].lower() if ":" in action else "*"


def is_wildcard_action(a: str) -> bool:
    return a == "*" or a.endswith(":*")


def is_destructive(a: str) -> bool:
    return action_verb(a).startswith(_DESTRUCTIVE)


def is_data_modifying(a: str) -> bool:
    """Actions that overwrite or remove data/configuration (Put*, Modify*, Delete* ...)."""
    return is_wildcard_action(a) or action_verb(a).startswith(_DESTRUCTIVE + ("put", "modify"))


def is_write(a: str) -> bool:
    return is_wildcard_action(a) or action_verb(a).startswith(_WRITE)


def is_list_only(actions: list[str]) -> bool:
    """True if every action is a Describe*/List* call.

    Many of these AWS APIs do not support resource-level permissions, so
    Resource '*' is the only valid choice and is not a misconfiguration.
    """
    return bool(actions) and all(action_verb(a).startswith(_READ_ONLY_VERBS) for a in actions)


def cond_blob(stmt: dict) -> str:
    return json.dumps(stmt.get("Condition") or {}).lower()


def has_mfa(stmt: dict) -> bool:
    return "multifactorauth" in cond_blob(stmt)


def has_sse(stmt: dict) -> bool:
    return "server-side-encryption" in cond_blob(stmt)


def principal_values(stmt: dict) -> list[str]:
    p = stmt.get("Principal")
    if p is None:
        return []
    if isinstance(p, str):
        return [p]
    vals: list[str] = []
    if isinstance(p, dict):
        for v in p.values():
            vals += [str(x) for x in as_list(v)]
    return vals


def resource_service(arn: str) -> str:
    parts = arn.split(":")
    return parts[2].lower() if len(parts) > 2 and parts[0] == "arn" else ""


FEATURE_NAMES = [
    "n_statements", "n_allow", "n_deny", "total_actions", "max_actions_per_stmt",
    "n_services", "allow_action_star", "allow_service_wildcards", "allow_resource_star",
    "allow_resource_star_non_list", "deny_resource_star", "full_admin", "public_principal",
    "public_principal_unconditioned", "cross_account_principal", "cross_account_no_externalid",
    "passrole_on_star", "privesc_actions", "strong_privesc_actions", "privesc_on_star",
    "notaction_allow", "n_conditions", "frac_allow_with_condition", "has_mfa_condition",
    "has_ip_condition", "has_sse_condition", "has_secure_transport", "s3_put_without_sse",
    "destructive_without_mfa", "write_without_condition", "action_resource_service_mismatch",
    "is_prod", "prod_write_without_mfa", "prod_no_conditions", "is_user", "mfa_enabled",
    "access_key_age_days", "last_used_days", "policy_inline",
]


def extract(policy: dict, context: dict) -> dict[str, float]:
    f = dict.fromkeys(FEATURE_NAMES, 0.0)
    stmts = statements(policy)
    is_prod = context.get("environment") == "prod"
    account = context.get("account_id", "")
    services: set[str] = set()
    allow_with_cond = 0

    f["n_statements"] = len(stmts)
    for s in stmts:
        allow = s.get("Effect", "Allow") == "Allow"
        actions = [str(a) for a in as_list(s.get("Action"))]
        low = [a.lower() for a in actions]
        resources = [str(r) for r in as_list(s.get("Resource"))]
        star_res = "*" in resources
        blob = cond_blob(s)
        has_cond = bool(s.get("Condition"))

        f["total_actions"] += len(actions)
        f["max_actions_per_stmt"] = max(f["max_actions_per_stmt"], len(actions))
        services.update(action_service(a) for a in actions)
        if has_cond:
            f["n_conditions"] += 1
            f["has_mfa_condition"] = max(f["has_mfa_condition"], float("multifactorauth" in blob))
            f["has_ip_condition"] = max(f["has_ip_condition"], float("sourceip" in blob))
            f["has_sse_condition"] = max(f["has_sse_condition"], float("server-side-encryption" in blob))
            f["has_secure_transport"] = max(f["has_secure_transport"], float("securetransport" in blob))

        if not allow:
            f["n_deny"] += 1
            f["deny_resource_star"] += float(star_res)
            continue

        f["n_allow"] += 1
        allow_with_cond += has_cond
        f["allow_action_star"] += float("*" in actions)
        f["allow_service_wildcards"] += sum(a.endswith(":*") for a in actions)
        f["notaction_allow"] += float("NotAction" in s)
        if star_res:
            f["allow_resource_star"] += 1
            if "NotAction" in s or not is_list_only(actions):
                f["allow_resource_star_non_list"] += 1
        if "*" in actions and star_res:
            f["full_admin"] += 1

        principals = principal_values(s)
        if "*" in principals:
            f["public_principal"] += 1
            f["public_principal_unconditioned"] += float(not has_cond)
        external = [p for p in principals if p.startswith("arn:aws:iam::") and (not account or account not in p)]
        if external:
            f["cross_account_principal"] += 1
            f["cross_account_no_externalid"] += float("externalid" not in blob)

        n_pe = sum(a in PRIV_ESC_ACTIONS for a in low)
        f["privesc_actions"] += n_pe
        f["strong_privesc_actions"] += sum(a in STRONG_PRIV_ESC for a in low)
        if star_res and n_pe:
            f["privesc_on_star"] += 1
        if star_res and ("iam:passrole" in low or "iam:*" in low or "*" in low):
            f["passrole_on_star"] += 1

        if "s3:putobject" in low and "server-side-encryption" not in blob:
            f["s3_put_without_sse"] += 1
        destructive = any(is_destructive(a) for a in actions)
        writes = any(is_write(a) for a in actions) or "NotAction" in s
        if destructive and "multifactorauth" not in blob:
            f["destructive_without_mfa"] += 1
        if writes and not has_cond:
            f["write_without_condition"] += 1
        if is_prod and writes and "multifactorauth" not in blob:
            f["prod_write_without_mfa"] += 1

        res_services = {resource_service(r) for r in resources} - {""}
        act_services = {action_service(a) for a in actions} - {"*"}
        if res_services and act_services and not act_services <= res_services:
            f["action_resource_service_mismatch"] += 1

    f["n_services"] = len(services - {"*"})
    f["frac_allow_with_condition"] = allow_with_cond / f["n_allow"] if f["n_allow"] else 0.0
    f["is_prod"] = float(is_prod)
    f["prod_no_conditions"] = float(is_prod and f["n_conditions"] == 0)
    f["is_user"] = float(context.get("entity_type") == "user")
    f["mfa_enabled"] = float(bool(context.get("mfa_enabled", True)))
    f["access_key_age_days"] = float(context.get("access_key_age_days", 90))
    f["last_used_days"] = float(context.get("last_used_days", 30))
    f["policy_inline"] = float(context.get("policy_type") == "inline")
    return f


def feature_vector(policy: dict, context: dict) -> np.ndarray:
    f = extract(policy, context)
    return np.asarray([f[n] for n in FEATURE_NAMES], dtype=np.float32)


def feature_matrix(records: list[dict]) -> np.ndarray:
    return np.stack([feature_vector(r["policy_document"], record_context(r)) for r in records])


# ---------------------------------------------------------------------------
# Extra features for REAL policies: where in the ARN the wildcard sits, how
# read-only the actions are, and how much is unresolved Terraform (REF).
# Kept separate so the saved synthetic models keep their original input size.
# ---------------------------------------------------------------------------
REAL_EXTRA_NAMES = [
    "res_exact_star", "res_wild_region_or_account", "res_wild_final_segment_only", "res_wild_other",
    "act_exact_star", "act_service_star", "act_partial_wildcard", "act_readonly_wildcard",
    "star_res_with_readonly_actions", "star_res_with_write_actions", "ref_in_actions", "ref_in_resources",
    "frac_statements_with_wildcard", "n_distinct_services", "all_actions_readonly",
]
_READONLY = ("get", "list", "describe", "batchget", "view", "lookup", "search", "select", "scan", "query")


def extract_real_extra(policy: dict) -> list[float]:
    f = dict.fromkeys(REAL_EXTRA_NAMES, 0.0)
    stmts = [s for s in statements(policy) if s.get("Effect", "Allow") == "Allow"]
    services, wild_stmts, all_ro = set(), 0, bool(stmts)
    for s in stmts:
        acts = [str(a) for a in as_list(s.get("Action"))]
        ress = [str(r) for r in as_list(s.get("Resource"))]
        verbs = [action_verb(a) for a in acts]
        readonly = bool(acts) and all(v.startswith(_READONLY) for v in verbs)
        all_ro = all_ro and readonly
        services.update(action_service(a) for a in acts)
        f["ref_in_actions"] += sum("REF" in a for a in acts)
        f["ref_in_resources"] += sum("REF" in r for r in ress)
        stmt_wild = False
        for a in acts:
            if a == "*":
                f["act_exact_star"] += 1; stmt_wild = True
            elif a.endswith(":*"):
                f["act_service_star"] += 1; stmt_wild = True
            elif "*" in a:
                f["act_partial_wildcard"] += 1; stmt_wild = True
                if action_verb(a).startswith(_READONLY):
                    f["act_readonly_wildcard"] += 1
        for r in ress:
            if r == "*":
                f["res_exact_star"] += 1; stmt_wild = True
                f["star_res_with_readonly_actions" if readonly else "star_res_with_write_actions"] += 1
            elif "*" in r:
                parts = r.split(":")
                if len(parts) >= 6 and parts[0] == "arn" and any("*" in x for x in parts[3:5]):
                    f["res_wild_region_or_account"] += 1; stmt_wild = True
                elif len(parts) >= 6 and parts[0] == "arn" and "*" not in ":".join(parts[:5]):
                    f["res_wild_final_segment_only"] += 1
                else:
                    f["res_wild_other"] += 1
        wild_stmts += stmt_wild
    f["frac_statements_with_wildcard"] = wild_stmts / len(stmts) if stmts else 0.0
    f["n_distinct_services"] = float(len(services - {"*"}))
    f["all_actions_readonly"] = float(all_ro)
    return [f[n] for n in REAL_EXTRA_NAMES]


def feature_matrix_real(records: list[dict]) -> np.ndarray:
    base = feature_matrix(records)
    extra = np.asarray([extract_real_extra(r["policy_document"]) for r in records], dtype=np.float32)
    return np.hstack([base, extra])
