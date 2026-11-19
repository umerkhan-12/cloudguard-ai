"""Rule-based IAM policy scanner (the "security rules" side of the comparison).

Each rule is a small deterministic check written from IAM security practice
(least privilege, AWS Well-Architected, CIS AWS Foundations), in the spirit of
tools such as Checkov, tfsec and IAM Access Analyzer.  The rules were written
from that knowledge and then *measured* on the dataset - they are not fitted
to it, which is the point of comparing them with learned models.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .iam_data import as_list, statements
from .iam_features import (PRIV_ESC_ACTIONS, STRONG_PRIV_ESC, cond_blob, has_mfa, is_data_modifying,
                           is_destructive, is_list_only, is_wildcard_action, principal_values)

SEVERITY_WEIGHT = {"critical": 1.0, "high": 0.8, "medium": 0.55, "low": 0.2}


@dataclass
class Finding:
    rule_id: str
    tag: str            # dataset vulnerability tag this rule corresponds to
    severity: str
    title: str
    statement: int      # index of the offending statement, -1 = whole policy
    detail: str
    fix: str

    def to_dict(self) -> dict:
        return asdict(self)


def _stmt_parts(s: dict):
    actions = [str(a) for a in as_list(s.get("Action"))]
    resources = [str(r) for r in as_list(s.get("Resource"))]
    return actions, [a.lower() for a in actions], resources


def scan(policy: dict, context: dict | None = None) -> list[Finding]:
    """Run every rule and return the findings (empty list = compliant)."""
    context = context or {}
    is_prod = context.get("environment") == "prod"
    account = str(context.get("account_id", ""))
    out: list[Finding] = []
    stmts = statements(policy)

    for i, s in enumerate(stmts):
        if s.get("Effect", "Allow") != "Allow":
            continue                      # Deny statements only ever reduce access
        actions, low, resources = _stmt_parts(s)
        star_res = "*" in resources
        blob = cond_blob(s)
        has_cond = bool(s.get("Condition"))
        principals = principal_values(s)

        if "*" in actions and star_res:
            out.append(Finding("CG-IAM-001", "full_admin", "critical", "Full administrator access", i,
                               "Allow on Action '*' and Resource '*'.",
                               "Replace with the specific actions and ARNs the workload needs."))
        wild = [a for a in actions if is_wildcard_action(a)]
        if wild:
            out.append(Finding("CG-IAM-002", "wildcard_action", "high", "Wildcard action", i,
                               f"Allow grants {', '.join(wild)}.",
                               "List the individual actions instead of using a wildcard."))
        if star_res and ("NotAction" in s or not is_list_only(actions)):
            out.append(Finding("CG-IAM-003", "wildcard_resource", "medium", "Wildcard resource", i,
                               "Allow applies to Resource '*'.",
                               "Scope the statement to specific resource ARNs."))
        if "*" in principals and not has_cond:
            out.append(Finding("CG-IAM-004", "public_principal", "critical", "Public principal", i,
                               "Principal '*' with no condition: anyone can use this statement.",
                               "Name the allowed principals or add a restricting condition."))
        if star_res and "iam:passrole" in low:
            out.append(Finding("CG-IAM-005", "passrole_wildcard", "high", "Unrestricted iam:PassRole", i,
                               "iam:PassRole is allowed on every role.",
                               "Limit Resource to the role ARNs needed and add iam:PassedToService."))
        strong = [a for a in actions if a.lower() in STRONG_PRIV_ESC]
        pe = [a for a in actions if a.lower() in PRIV_ESC_ACTIONS]
        if strong or len(pe) >= 2:
            out.append(Finding("CG-IAM-006", "privilege_escalation", "high",
                               "Privilege-escalation actions", i,
                               f"Grants {', '.join(pe)}.",
                               "Remove IAM write actions or restrict them with a permissions boundary."))
        if "NotAction" in s:
            out.append(Finding("CG-IAM-007", "notaction_allow", "high", "Allow with NotAction", i,
                               "Allow + NotAction grants everything except the listed actions.",
                               "Use an explicit Action list."))
        if "s3:putobject" in low and "server-side-encryption" not in blob:
            out.append(Finding("CG-IAM-008", "missing_encryption", "medium",
                               "S3 writes without encryption enforcement", i,
                               "s3:PutObject is allowed without an s3:x-amz-server-side-encryption condition.",
                               "Add a condition requiring server-side encryption."))
        if is_prod and any(is_destructive(a) for a in actions) and not has_mfa(s):
            out.append(Finding("CG-IAM-009", "no_mfa_on_privileged", "medium",
                               "Destructive action without MFA in production", i,
                               "Delete-type actions are allowed in prod with no MFA condition.",
                               "Require aws:MultiFactorAuthPresent for destructive actions."))
        external = [p for p in principals
                    if p.startswith("arn:aws:iam::") and (not account or account not in p)]
        if external and "externalid" not in blob:
            out.append(Finding("CG-IAM-010", "cross_account_no_externalid", "high",
                               "Cross-account trust without ExternalId", i,
                               f"{external[0]} is trusted with no sts:ExternalId condition.",
                               "Add a StringEquals sts:ExternalId condition (confused-deputy protection)."))

    allows = [s for s in stmts if s.get("Effect", "Allow") == "Allow"]
    modifies = any(is_data_modifying(str(a)) for s in allows for a in as_list(s.get("Action")))
    if is_prod and modifies and not any(s.get("Condition") for s in allows):
        out.append(Finding("CG-IAM-011", "no_condition_constraints", "medium",
                           "Production data-modifying access with no guardrail conditions", -1,
                           "No Allow statement carries a Condition (MFA, source IP, encryption).",
                           "Add conditions such as MFA or source-IP restrictions for prod writes."))
    return out


def risk_score(findings: list[Finding]) -> float:
    """0..1 score: the worst finding dominates, extra findings add a little."""
    if not findings:
        return 0.0
    w = sorted((SEVERITY_WEIGHT[f.severity] for f in findings), reverse=True)
    return min(1.0, w[0] + 0.03 * (len(w) - 1))


def predict(policy: dict, context: dict | None = None) -> dict:
    findings = scan(policy, context)
    tags = sorted({f.tag for f in findings})
    return {"verdict": int(bool(findings)), "score": risk_score(findings),
            "tags": tags, "findings": [f.to_dict() for f in findings]}


# ---------------------------------------------------------------------------
# Naive baseline: what a quick "grep for wildcards" check would do.
# ---------------------------------------------------------------------------
def naive_predict(policy: dict, context: dict | None = None) -> dict:
    hits = 0
    for s in statements(policy):
        vals = as_list(s.get("Action")) + as_list(s.get("Resource")) + principal_values(s)
        hits += any(str(v) == "*" or str(v).endswith(":*") for v in vals) or "NotAction" in s
    return {"verdict": int(hits > 0), "score": min(1.0, 0.5 + 0.1 * hits) if hits else 0.0}
