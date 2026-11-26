"""Loading, cleaning and splitting of the IAM policy dataset.

Two properties of the published dataset matter for a fair experiment and are
handled here:

1. Label leakage through ``Sid``.  The generator names every injected statement
   (``AdminAccess``, ``PassAnyRole`` ...), so a text model can read the answer.
   ``clean_policy`` removes Sids; the leakage experiment keeps them on purpose.
2. Near-duplicates.  Policies are template-built, so the same policy can occur
   several times.  ``make_splits`` groups identical policies so that a policy
   never appears in both train and test.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from typing import Any, Iterable

import numpy as np

from . import config as C

_ACCOUNT = re.compile(r"\b\d{12}\b")


def as_list(x: Any) -> list:
    if x is None:
        return []
    return list(x) if isinstance(x, (list, tuple)) else [x]


def statements(policy: dict) -> list[dict]:
    return [s for s in as_list(policy.get("Statement")) if isinstance(s, dict)]


def load_records(path=None) -> list[dict]:
    path = path or C.IAM_JSON
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def clean_policy(policy: dict, keep_sid: bool = False) -> dict:
    """Policy with Sids removed and statements in a canonical order.

    Sorting removes a second artefact: injected statements are always appended
    last, so their position alone hints at the label.
    """
    out = []
    for s in statements(policy):
        s = {k: v for k, v in s.items() if keep_sid or k != "Sid"}
        out.append(s)
    out.sort(key=lambda s: json.dumps({k: v for k, v in s.items() if k != "Sid"}, sort_keys=True))
    return {"Version": policy.get("Version", "2012-10-17"), "Statement": out}


def record_context(rec: dict) -> dict:
    """Flat context dict (environment, MFA, entity type ...) for one record."""
    ctx = dict(rec.get("context") or {})
    return {
        "entity_type": rec.get("entity_type", ctx.get("entity_type", "role")),
        "environment": ctx.get("Environment", ctx.get("environment", "dev")),
        "mfa_enabled": bool(ctx.get("MFAEnabled", ctx.get("mfa_enabled", True))),
        "access_key_age_days": int(ctx.get("AccessKeyAgeDays", ctx.get("access_key_age_days", 90))),
        "last_used_days": int(ctx.get("LastUsedDays", ctx.get("last_used_days", 30))),
        "policy_type": ctx.get("PolicyType", ctx.get("policy_type", "managed")),
        "account_id": str(ctx.get("AccountId", ctx.get("account_id", ""))),
    }


def policy_to_text(policy: dict, context: dict | None = None, keep_sid: bool = False) -> str:
    """Compact text form of a policy for text models (TF-IDF, CodeBERT, LLM)."""
    body = json.dumps(clean_policy(policy, keep_sid), separators=(",", ":"), sort_keys=True)
    body = _ACCOUNT.sub("ACCT", body)
    if not context:
        return body
    head = (f"entity={context['entity_type']} env={context['environment']} "
            f"mfa={'on' if context['mfa_enabled'] else 'off'} type={context['policy_type']}")
    return head + "\n" + body


def record_text(rec: dict, keep_sid: bool = False) -> str:
    """Text form of a record; real policies carry no IAM context, so no header is added."""
    context = record_context(rec) if rec.get("context") else None
    return policy_to_text(rec["policy_document"], context, keep_sid)


def policy_hash(policy: dict) -> str:
    text = _ACCOUNT.sub("ACCT", json.dumps(clean_policy(policy), sort_keys=True))
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def label_matrix(records: Iterable[dict], tag_names=None) -> np.ndarray:
    """[n, 1 + len(tags)] array: column 0 = misconfigured, columns 1.. = the tags."""
    tag_names = C.IAM_VULNS if tag_names is None else list(tag_names)
    rows = []
    for r in records:
        tags = set(r.get("vulnerabilities") or [])
        rows.append([int(r["label"])] + [int(v in tags) for v in tag_names])
    return np.asarray(rows, dtype=np.int64)


def make_splits(records: list[dict], seed: int = C.SEED,
                frac=(0.70, 0.15, 0.15)) -> dict[str, str]:
    """Stratified, duplicate-safe train/val/test split -> {profile_id: split}."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        groups[policy_hash(r["policy_document"])].append(r)

    by_class: dict[int, list[str]] = {0: [], 1: []}
    for g, rs in sorted(groups.items()):
        by_class[max(r["label"] for r in rs)].append(g)

    rng = random.Random(seed)
    assign: dict[str, str] = {}
    for cls in (0, 1):
        gs = by_class[cls]
        rng.shuffle(gs)
        n_train = round(len(gs) * frac[0])
        n_val = round(len(gs) * frac[1])
        for i, g in enumerate(gs):
            split = "train" if i < n_train else "val" if i < n_train + n_val else "test"
            for r in groups[g]:
                assign[r["profile_id"]] = split
    return assign


def load_splits(records: list[dict] | None = None, regenerate: bool = False) -> dict[str, list[dict]]:
    """Records grouped as {'train': [...], 'val': [...], 'test': [...]}.

    The assignment is saved to ``data/processed/iam_splits.json`` so every model
    (local or on Colab) is trained and tested on exactly the same policies.
    """
    records = records or load_records()
    if C.IAM_SPLITS.exists() and not regenerate:
        assign = json.loads(C.IAM_SPLITS.read_text())
    else:
        assign = make_splits(records)
        C.IAM_SPLITS.parent.mkdir(parents=True, exist_ok=True)
        C.IAM_SPLITS.write_text(json.dumps(assign, indent=0))
    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for r in records:
        out[assign[r["profile_id"]]].append(r)
    return out


def load_ood() -> list[dict]:
    """Hand-written challenge policies in a different style from the dataset."""
    with open(C.IAM_OOD, encoding="utf-8") as fh:
        return json.load(fh)["policies"]


def parse_policy_input(text: str) -> dict:
    """Parse what a user pastes in the GUI: a policy, or a full dataset record."""
    obj = json.loads(text)
    if isinstance(obj, dict) and "policy_document" in obj:
        obj = obj["policy_document"]
    if isinstance(obj, dict) and "PolicyDocument" in obj:
        obj = obj["PolicyDocument"]
    if not isinstance(obj, dict) or "Statement" not in obj:
        raise ValueError("Not an IAM policy: expected a JSON object with a 'Statement' field.")
    if not statements(obj):
        raise ValueError("The policy has no statements.")
    return obj
