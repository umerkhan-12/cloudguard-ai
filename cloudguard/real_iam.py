"""Real-world IAM policies, harvested from real Terraform files.

The IaC Violation Detection dataset contains ~40k real Terraform files from
GitHub, each labelled with the scanner rules it violates.  Many of them define
IAM policies.  This module extracts those policies and labels them with the
scanner's own verdict for the *wildcard* rule (tfsec/Trivy ``AVD-AWS-0057``,
"IAM policy should avoid use of wildcards").

The label is only valid where it can be attributed to one policy:

* file label 0  ->  every extracted, referenced policy in it is a negative
                    (the scanner found no wildcard anywhere in the file);
* file label 1  ->  a positive only if the file has exactly ONE policy source,
                    it was parsed, and no unreferenced policy document exists;
                    otherwise the file is dropped (we cannot tell which policy
                    the scanner meant).

    python -m cloudguard.real_iam          # build data/processed/real_iam.json
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict

from . import config as C
from . import iam_data as D
from .hcl_value import REF, HclError, parse_value, parse_value_prefix
from .tf_data import load_csv
from .tf_rules import parse_blocks, sub_blocks

WILDCARD_RULE = "AVD-AWS-0057"
POLICY_RESOURCES = ("aws_iam_policy", "aws_iam_role_policy", "aws_iam_user_policy",
                    "aws_iam_group_policy")
REAL_PROCESSED = C.PROCESSED / "real_iam.json"
REAL_SPLITS = C.PROCESSED / "real_iam_splits.json"
REAL_LABELS = ["wildcard"]            # one scanner-derived label

_DOC_REF = re.compile(r"data\.aws_iam_policy_document\.([A-Za-z0-9_\-]+)(?:\[[^\]]*\])?\.json")


# ----------------------------------------------------------------- extraction
def _attr(body: str, name: str):
    """Parsed value of ``name = <expr>`` inside a block body (first occurrence)."""
    m = re.search(rf"(?m)^[ \t]*{name}[ \t]*=[ \t]*", body)
    if not m:
        return None, None
    rest = body[m.end():]
    raw_line = rest.split("\n", 1)[0]
    try:
        val, _ = parse_value_prefix(rest)
    except HclError:
        return HclError, raw_line
    return val, raw_line


def _as_list(v):
    if v is None:
        return None
    return v if isinstance(v, list) else [v]


def _strs(v):
    v = _as_list(v)
    if v is None:
        return None
    return [x if isinstance(x, str) else REF for x in v]


def doc_to_policy(body: str) -> dict:
    """``data "aws_iam_policy_document"`` body -> IAM policy JSON dict."""
    if re.search(r'(?m)^[ \t]*dynamic\s+"statement"', body):
        raise HclError("dynamic statements")
    stmts = []
    for st in sub_blocks(body, "statement"):
        effect, _ = _attr(st, "effect")
        effect = effect if isinstance(effect, str) and effect in ("Allow", "Deny") else "Allow"
        s: dict = {"Effect": effect}
        for key, field in (("actions", "Action"), ("not_actions", "NotAction"),
                           ("resources", "Resource"), ("not_resources", "NotResource")):
            val, _ = _attr(st, key)
            if val is HclError:
                raise HclError(key)
            if val is not None:
                s[field] = _strs(val)
        principals: dict = {}
        for pb in sub_blocks(st, "principals"):
            ptype, _ = _attr(pb, "type")
            ids, _ = _attr(pb, "identifiers")
            if isinstance(ptype, str) and ids not in (None, HclError):
                principals.setdefault(ptype, []).extend(_strs(ids))
        if principals:
            s["Principal"] = principals
        cond: dict = {}
        for cb in sub_blocks(st, "condition"):
            test, _ = _attr(cb, "test")
            var, _ = _attr(cb, "variable")
            vals, _ = _attr(cb, "values")
            if isinstance(test, str) and isinstance(var, str):
                cond.setdefault(test, {})[var] = _strs(vals) if vals not in (None, HclError) else [REF]
        if cond:
            s["Condition"] = cond
        stmts.append(s)
    return {"Version": "2012-10-17", "Statement": stmts}


def _normalise(obj) -> dict | None:
    """Make an arbitrary decoded value a plain IAM policy dict (or None)."""
    if isinstance(obj, dict) and "__json__" in obj:
        obj = obj["__json__"]
    if not isinstance(obj, dict) or "Statement" not in obj:
        return None
    stmts = obj["Statement"]
    stmts = [stmts] if isinstance(stmts, dict) else stmts
    if not isinstance(stmts, list) or not stmts or not all(isinstance(s, dict) for s in stmts):
        return None
    out = []
    for s in stmts:
        s = {k: v for k, v in s.items() if k != "Sid"}
        s.setdefault("Effect", "Allow")
        # one representation for every source (JSON string vs list, scalar vs list), so the
        # way a policy was written in Terraform cannot reveal where it came from
        for key in ("Action", "NotAction", "Resource", "NotResource"):
            if key in s:
                s[key] = [x if isinstance(x, str) else REF for x in D.as_list(s[key])]
        if isinstance(s.get("Principal"), str):
            s["Principal"] = {"AWS": [s["Principal"]]}
        elif isinstance(s.get("Principal"), dict):
            s["Principal"] = {k: [x if isinstance(x, str) else REF for x in D.as_list(v)]
                              for k, v in s["Principal"].items()}
        out.append(s)
    return {"Version": "2012-10-17", "Statement": out}


def extract_policies(code: str) -> dict:
    """Policies found in one Terraform file.

    Returns ``{"policies": [{source, address, policy}], "unparsed": int,
    "orphans": int}``: ``unparsed`` = policy resources we could not read
    (variables, file(), dynamic blocks ...), ``orphans`` = policy documents
    that no policy resource in the file references.
    """
    blocks = parse_blocks(code)
    docs = {b.name: b for b in blocks if b.kind == "data" and b.type == "aws_iam_policy_document"}
    used: set[str] = set()
    policies, unparsed = [], 0
    for b in blocks:
        if b.kind != "resource" or b.type not in POLICY_RESOURCES:
            continue
        val, raw = _attr(b.body, "policy")
        if val is None:
            unparsed += 1
            continue
        ref = _DOC_REF.search(raw or "")
        try:
            if ref:                                          # policy = data.aws_iam_policy_document.X.json
                used.add(ref.group(1))
                if ref.group(1) not in docs:
                    raise HclError("missing document")
                pol, source = _normalise(doc_to_policy(docs[ref.group(1)].body)), "datadoc"
            elif isinstance(val, dict) and "__json__" in val:
                pol, source = _normalise(val), "jsonencode"
            elif isinstance(val, str) and val != REF:
                pol, source = _normalise(json.loads(val)), "heredoc"
            else:
                raise HclError("opaque")
        except (HclError, json.JSONDecodeError, KeyError, TypeError):
            pol, source = None, ""
        if pol is None:
            unparsed += 1
        else:
            policies.append({"source": source, "address": b.address, "policy": pol})
    orphans = sum(1 for name in docs if name not in used)
    return {"policies": policies, "unparsed": unparsed, "orphans": orphans}


# ------------------------------------------------------------ scanner emulation
def tfsec_like(policy: dict, resource_rule: str = "star") -> int:
    """Plain wildcard check, the way tfsec describes AVD-AWS-0057.

    ``resource_rule``: "star" = Resource exactly "*";  "any" = any "*" in a
    resource string (so ``arn:aws:s3:::b/*`` also counts).
    """
    for s in D.statements(policy):
        if s.get("Effect", "Allow") != "Allow":
            continue
        for a in D.as_list(s.get("Action")):
            if isinstance(a, str) and "*" in a:
                return 1
        for r in D.as_list(s.get("Resource")):
            if isinstance(r, str) and (r == "*" if resource_rule == "star" else "*" in r):
                return 1
    return 0


# ------------------------------------------------------------------- dataset
def canonical(policy: dict) -> str:
    return D.policy_hash(policy)


def shape_signature(policy: dict) -> str:
    """Near-duplicate key: same effects/actions/principal/condition shape, any resource names."""
    parts = []
    for s in D.statements(policy):
        res = ["*" if r == "*" else ("*-suffix" if str(r).endswith("*") else "name")
               for r in D.as_list(s.get("Resource"))]
        parts.append(json.dumps([s.get("Effect"), sorted(map(str, D.as_list(s.get("Action")))),
                                 sorted(map(str, D.as_list(s.get("NotAction")))), sorted(set(res)),
                                 json.dumps(s.get("Principal"), sort_keys=True, default=str),
                                 sorted(json.dumps(s.get("Condition") or {}, sort_keys=True))[:1] and
                                 sorted((s.get("Condition") or {}).keys())]))
    return hashlib.sha1("|".join(sorted(parts)).encode()).hexdigest()[:16]


def harvest(frames: dict) -> tuple[list[dict], dict]:
    """Walk every Terraform file and keep the policies whose label is attributable."""
    stats: Counter = Counter()
    raw: list[dict] = []
    for origin, df in frames.items():
        for code, rules in zip(df["tf_code"], df["rules"]):
            if "aws_iam" not in code:
                continue
            stats["files_with_iam_resources"] += 1
            ex = extract_policies(code)
            stats["policies_parsed"] += len(ex["policies"])
            stats["sources_unparsed"] += ex["unparsed"]
            n_sources = len(ex["policies"]) + ex["unparsed"]
            if n_sources == 0 and ex["orphans"] == 0:
                continue
            file_label = int(WILDCARD_RULE in rules)
            for p in ex["policies"]:
                if file_label == 0:
                    label, why = 0, "clean file"
                elif n_sources == 1 and ex["orphans"] == 0:
                    label, why = 1, "single policy in a flagged file"
                else:
                    stats["dropped_ambiguous_positive"] += 1
                    continue
                raw.append({"policy": p["policy"], "label": label, "source": p["source"],
                            "origin": origin, "attribution": why,
                            "file_orphans": ex["orphans"], "file_sources": n_sources})
    return raw, dict(stats)


def build_records(raw: list[dict]) -> tuple[list[dict], dict]:
    """Deduplicate on the canonical policy; drop label conflicts; add group ids."""
    by_hash: dict[str, list[dict]] = defaultdict(list)
    for r in raw:
        by_hash[canonical(r["policy"])].append(r)
    records, conflicts = [], 0
    for h, rs in sorted(by_hash.items()):
        labels = {r["label"] for r in rs}
        if len(labels) > 1:
            conflicts += 1
            continue
        first = rs[0]
        records.append({
            "profile_id": f"real-{h}", "entity_name": f"{first['source']}-{h[:6]}",
            "entity_type": "role", "context": {}, "policy_document": first["policy"],
            "label": first["label"], "label_text": "wildcard" if first["label"] else "clean",
            "vulnerabilities": [], "source": first["source"], "copies": len(rs),
            "origins": sorted({r["origin"] for r in rs}), "shape": shape_signature(first["policy"]),
        })
    return records, {"unique_policies": len(records), "label_conflicts_dropped": conflicts}


def make_splits(records: list[dict], seed: int = C.SEED, frac=(0.70, 0.15, 0.15)) -> dict[str, str]:
    """Group split on the *shape* signature, balanced per class, largest groups first."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        groups[r["shape"]].append(r)
    rng = random.Random(seed)
    order = sorted(groups, key=lambda g: (-len(groups[g]), g))
    rng.shuffle(order)
    order.sort(key=lambda g: -len(groups[g]))
    names = ("train", "val", "test")
    load = {c: dict.fromkeys(names, 0) for c in (0, 1)}
    totals = {c: sum(1 for r in records if r["label"] == c) for c in (0, 1)}
    assign: dict[str, str] = {}
    for g in order:
        rs = groups[g]
        c = max(r["label"] for r in rs)                    # a mixed group counts as positive
        deficit = {n: frac[i] * totals[c] - load[c][n] for i, n in enumerate(names)}
        best = max(names, key=lambda n: (deficit[n], rng.random()))
        for r in rs:
            assign[r["profile_id"]] = best
            load[r["label"]][best] += 1
    return assign


def build(write: bool = True) -> tuple[list[dict], dict]:
    frames = {}
    for origin, path in (("train", C.TF_TRAIN), ("eval", C.TF_EVAL), ("gold", C.TF_GOLD)):
        if path.exists() and path.stat().st_size > 10_000:
            frames[origin] = load_csv(path)
    raw, stats = harvest(frames)
    records, more = build_records(raw)
    stats.update(more)
    stats["terraform_files"] = {k: len(v) for k, v in frames.items()}
    stats["positives"] = sum(r["label"] for r in records)
    stats["by_source"] = dict(Counter(r["source"] for r in records))
    if write:
        C.PROCESSED.mkdir(parents=True, exist_ok=True)
        assign = make_splits(records)
        REAL_PROCESSED.write_text(json.dumps(records))
        REAL_SPLITS.write_text(json.dumps(assign))
        split_counts = {s: {"n": sum(1 for r in records if assign[r["profile_id"]] == s),
                            "flagged": sum(r["label"] for r in records if assign[r["profile_id"]] == s)}
                        for s in ("train", "val", "test")}
        stats["splits"] = split_counts
        stats["splits_sha1"] = hashlib.sha1(REAL_SPLITS.read_bytes()).hexdigest()[:12]
        C.RESULTS.mkdir(parents=True, exist_ok=True)
        (C.RESULTS / "iamreal_dataset_stats.json").write_text(json.dumps(
            {"key": "iamreal_dataset_stats", "task": "iam_real", "family": "stats", **stats}, indent=1))
    return records, stats


def load_real_splits() -> dict[str, list[dict]]:
    records = json.loads(REAL_PROCESSED.read_text())
    assign = json.loads(REAL_SPLITS.read_text())
    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for r in records:
        out[assign[r["profile_id"]]].append(r)
    return out


def main() -> None:
    records, stats = build()
    print(json.dumps(stats, indent=1))
    sp = load_real_splits()
    for k, v in sp.items():
        print(f"  {k:5s} {len(v):5d} policies, {sum(r['label'] for r in v):5d} flagged")


if __name__ == "__main__":
    main()
