"""Lightweight rule-based Terraform scanner.

A small set of hand-written checks for the most common AWS misconfigurations,
each mapped to the rule ID used by tfsec/Trivy (``AVD-AWS-xxxx``).  It works on
raw text with a tiny HCL block extractor - no Terraform parser, no variable
resolution - so it is a deliberately simple baseline: how far do a few dozen
hand-written checks get compared with a model trained on scanner output?
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from . import config as C

_COMMENT = re.compile(r"(?m)(^|\s)(#|//).*?$")
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)
_HEAD = re.compile(r'(?m)^[ \t]*(resource|data)\s+"([A-Za-z0-9_]+)"\s+"([^"]+)"\s*\{')


@dataclass
class Block:
    kind: str       # resource | data
    type: str       # aws_s3_bucket ...
    name: str
    body: str
    line: int

    @property
    def address(self) -> str:
        return f"{self.type}.{self.name}"


@dataclass
class TfFinding:
    rule_id: str
    title: str
    resource: str
    line: int
    fix: str
    severity: str = "medium"

    def to_dict(self) -> dict:
        return asdict(self)


def _strip_comments(code: str) -> str:
    code = _BLOCK_COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), code)
    return _COMMENT.sub(lambda m: m.group(1), code)


def _match_brace(text: str, open_idx: int) -> int:
    """Index just after the brace that closes the one at ``open_idx``."""
    depth, i, n, quote = 0, open_idx, len(text), False
    while i < n:
        ch = text[i]
        if quote:
            if ch == "\\":
                i += 1
            elif ch == '"':
                quote = False
        elif ch == '"':
            quote = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n


def parse_blocks(code: str) -> list[Block]:
    code = _strip_comments(code)
    out = []
    for m in _HEAD.finditer(code):
        end = _match_brace(code, m.end() - 1)
        out.append(Block(m.group(1), m.group(2), m.group(3), code[m.end():end - 1],
                         code.count("\n", 0, m.start()) + 1))
    return out


def sub_blocks(body: str, name: str) -> list[str]:
    """Bodies of nested blocks called ``name`` (plain or ``dynamic "name"``)."""
    out = []
    for m in re.finditer(rf'(?m)^[ \t]*(?:dynamic\s+"{name}"|{name})\s*=?\s*\{{', body):
        end = _match_brace(body, m.end() - 1)
        out.append(body[m.end():end - 1])
    return out


def top_level(body: str) -> str:
    """Body with the content of nested blocks removed."""
    out, depth, quote = [], 0, False
    for ch in body:
        if quote:
            quote = ch != '"'
        elif ch == '"':
            quote = True
        elif ch == "{":
            depth += 1
            continue
        elif ch == "}":
            depth -= 1
            continue
        if depth == 0:
            out.append(ch)
    return "".join(out)


def attr(body: str, name: str) -> str | None:
    m = re.search(rf"(?m)^[ \t]*{name}\s*=\s*(.+?)\s*$", body)
    return m.group(1) if m else None


def is_true(body: str, name: str) -> bool:
    v = attr(body, name)
    return v is not None and v.strip('"').lower() == "true"


def is_false(body: str, name: str) -> bool:
    v = attr(body, name)
    return v is not None and v.strip('"').lower() == "false"


def has_open_cidr(body: str) -> bool:
    return bool(re.search(r'"0\.0\.0\.0/0"|"::/0"', body))


FIX = {
    "AVD-AWS-0107": "Restrict ingress CIDRs to known address ranges.",
    "AVD-AWS-0104": "Restrict egress to the destinations the workload needs.",
    "AVD-AWS-0124": "Add a description to every security group rule.",
    "AVD-AWS-0099": "Add a description to the security group.",
    "AVD-AWS-0028": 'Add metadata_options { http_tokens = "required" }.',
    "AVD-AWS-0131": "Set encrypted = true on root_block_device.",
    "AVD-AWS-0130": 'Add metadata_options { http_tokens = "required" }.',
    "AVD-AWS-0178": "Create an aws_flow_log for the VPC.",
    "AVD-AWS-0164": "Set map_public_ip_on_launch = false.",
    "AVD-AWS-0040": "Set endpoint_public_access = false.",
    "AVD-AWS-0041": "Limit public_access_cidrs to trusted ranges.",
    "AVD-AWS-0039": "Add an encryption_config block for secrets.",
    "AVD-AWS-0089": "Enable server access logging for the bucket.",
    "AVD-AWS-0090": "Enable bucket versioning.",
    "AVD-AWS-0088": "Configure default server-side encryption.",
    "AVD-AWS-0132": "Encrypt with a customer-managed KMS key.",
    "AVD-AWS-0094": "Add an aws_s3_bucket_public_access_block.",
    "AVD-AWS-0086": "Set block_public_acls = true.",
    "AVD-AWS-0087": "Set block_public_policy = true.",
    "AVD-AWS-0091": "Set ignore_public_acls = true.",
    "AVD-AWS-0093": "Set restrict_public_buckets = true.",
    "AVD-AWS-0017": "Set kms_key_id on the log group.",
    "AVD-AWS-0066": 'Add tracing_config { mode = "Active" }.',
    "AVD-AWS-0057": "Replace '*' with specific actions and resource ARNs.",
    "AVD-AWS-0053": "Set internal = true unless the load balancer must be public.",
    "AVD-AWS-0052": "Set drop_invalid_header_fields = true.",
    "AVD-AWS-0054": "Use HTTPS, or redirect HTTP to HTTPS.",
    "AVD-AWS-0080": "Set storage_encrypted = true.",
    "AVD-AWS-0077": "Set backup_retention_period to more than 1 day.",
    "AVD-AWS-0177": "Set deletion_protection = true.",
    "AVD-AWS-0176": "Set iam_database_authentication_enabled = true.",
    "AVD-AWS-0133": "Set performance_insights_enabled = true.",
    "AVD-AWS-0030": "Set image_scanning_configuration { scan_on_push = true }.",
    "AVD-AWS-0031": 'Set image_tag_mutability = "IMMUTABLE".',
    "AVD-AWS-0033": "Add encryption_configuration with a KMS key.",
    "AVD-AWS-0034": "Enable the containerInsights cluster setting.",
}
IMPLEMENTED = sorted(FIX)

# tfsec's default severity for each implemented check; used to put the most serious finding first.
SEVERITY = {
    "AVD-AWS-0107": "critical", "AVD-AWS-0104": "critical", "AVD-AWS-0040": "critical",
    "AVD-AWS-0041": "critical", "AVD-AWS-0054": "critical",
    "AVD-AWS-0028": "high", "AVD-AWS-0131": "high", "AVD-AWS-0130": "high", "AVD-AWS-0164": "high",
    "AVD-AWS-0039": "high", "AVD-AWS-0088": "high", "AVD-AWS-0132": "high", "AVD-AWS-0086": "high",
    "AVD-AWS-0087": "high", "AVD-AWS-0091": "high", "AVD-AWS-0093": "high", "AVD-AWS-0057": "high",
    "AVD-AWS-0053": "high", "AVD-AWS-0052": "high", "AVD-AWS-0080": "high", "AVD-AWS-0030": "high",
    "AVD-AWS-0031": "high",
    "AVD-AWS-0178": "medium", "AVD-AWS-0089": "medium", "AVD-AWS-0090": "medium",
    "AVD-AWS-0077": "medium", "AVD-AWS-0177": "medium", "AVD-AWS-0176": "medium",
    "AVD-AWS-0124": "low", "AVD-AWS-0099": "low", "AVD-AWS-0094": "low", "AVD-AWS-0017": "low",
    "AVD-AWS-0066": "low", "AVD-AWS-0133": "low", "AVD-AWS-0033": "low", "AVD-AWS-0034": "low",
}
SEVERITY_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3}


def scan(code: str) -> list[TfFinding]:
    blocks = parse_blocks(code)
    types = {b.type for b in blocks if b.kind == "resource"}
    found: list[TfFinding] = []

    def hit(rule: str, b: Block) -> None:
        found.append(TfFinding(rule, C.rule_title(rule), b.address, b.line, FIX[rule],
                                 SEVERITY.get(rule, "medium")))

    pabs = [b for b in blocks if b.type == "aws_s3_bucket_public_access_block"]
    for b in blocks:
        if b.kind == "data":
            if b.type == "aws_iam_policy_document":
                for st in sub_blocks(b.body, "statement"):
                    if is_false(st, "effect") or re.search(r'effect\s*=\s*"Deny"', st):
                        continue
                    acts = attr(st, "actions") or ""
                    res = attr(st, "resources") or ""
                    if re.search(r'"[^"]*\*[^"]*"', acts) or re.search(r'"\*"', res):
                        hit("AVD-AWS-0057", b)
                        break
            continue
        t, body, top = b.type, b.body, top_level(b.body)

        if t == "aws_security_group":
            if attr(top, "description") is None:
                hit("AVD-AWS-0099", b)
            ing, egr = sub_blocks(body, "ingress"), sub_blocks(body, "egress")
            if any(has_open_cidr(x) for x in ing):
                hit("AVD-AWS-0107", b)
            if any(has_open_cidr(x) for x in egr):
                hit("AVD-AWS-0104", b)
            if any(attr(x, "description") is None for x in ing + egr):
                hit("AVD-AWS-0124", b)
        elif t == "aws_security_group_rule":
            kind = (attr(body, "type") or "").strip('"')
            if has_open_cidr(body):
                hit("AVD-AWS-0107" if kind == "ingress" else "AVD-AWS-0104", b)
            if attr(body, "description") is None:
                hit("AVD-AWS-0124", b)
        elif t in ("aws_vpc_security_group_ingress_rule", "aws_vpc_security_group_egress_rule"):
            if has_open_cidr(body):
                hit("AVD-AWS-0107" if "ingress" in t else "AVD-AWS-0104", b)
            if attr(body, "description") is None:
                hit("AVD-AWS-0124", b)
        elif t == "aws_instance":
            if not re.search(r'http_tokens\s*=\s*"required"', body):
                hit("AVD-AWS-0028", b)
            roots = sub_blocks(body, "root_block_device")
            if not roots or not all(is_true(r, "encrypted") for r in roots):
                hit("AVD-AWS-0131", b)
        elif t in ("aws_launch_configuration", "aws_launch_template"):
            if not re.search(r'http_tokens\s*=\s*"required"', body):
                hit("AVD-AWS-0130", b)
        elif t == "aws_vpc":
            if "aws_flow_log" not in types:
                hit("AVD-AWS-0178", b)
        elif t == "aws_subnet":
            if is_true(body, "map_public_ip_on_launch"):
                hit("AVD-AWS-0164", b)
        elif t == "aws_eks_cluster":
            private = is_false(body, "endpoint_public_access")
            if not private:
                hit("AVD-AWS-0040", b)
                cidrs = attr(body, "public_access_cidrs")
                if cidrs is None or "0.0.0.0/0" in cidrs or not cidrs.startswith("["):
                    hit("AVD-AWS-0041", b)
            if not sub_blocks(body, "encryption_config"):
                hit("AVD-AWS-0039", b)
        elif t == "aws_s3_bucket":
            if not sub_blocks(body, "logging") and "aws_s3_bucket_logging" not in types:
                hit("AVD-AWS-0089", b)
            versioned = any(is_true(v, "enabled") for v in sub_blocks(body, "versioning"))
            if not versioned and "aws_s3_bucket_versioning" not in types:
                hit("AVD-AWS-0090", b)
            sse_inline = sub_blocks(body, "server_side_encryption_configuration")
            sse_res = [x for x in blocks
                       if x.type == "aws_s3_bucket_server_side_encryption_configuration"]
            if not sse_inline and not sse_res:
                hit("AVD-AWS-0088", b)
            sse_text = " ".join(sse_inline + [x.body for x in sse_res])
            if "kms_master_key_id" not in sse_text:
                hit("AVD-AWS-0132", b)
            if not pabs:
                for rule in ("AVD-AWS-0094", "AVD-AWS-0086", "AVD-AWS-0087",
                             "AVD-AWS-0091", "AVD-AWS-0093"):
                    hit(rule, b)
        elif t == "aws_s3_bucket_public_access_block":
            for flag, rule in (("block_public_acls", "AVD-AWS-0086"),
                               ("block_public_policy", "AVD-AWS-0087"),
                               ("ignore_public_acls", "AVD-AWS-0091"),
                               ("restrict_public_buckets", "AVD-AWS-0093")):
                if not is_true(body, flag):
                    hit(rule, b)
        elif t == "aws_cloudwatch_log_group":
            if attr(body, "kms_key_id") is None:
                hit("AVD-AWS-0017", b)
        elif t == "aws_lambda_function":
            if not any(re.search(r'mode\s*=\s*"Active"', x) for x in sub_blocks(body, "tracing_config")):
                hit("AVD-AWS-0066", b)
        elif t in ("aws_iam_policy", "aws_iam_role_policy", "aws_iam_user_policy",
                   "aws_iam_group_policy"):
            if re.search(r'"?(Action|Resource)"?\s*[:=]\s*(\[[^\]]*?)?"[^"\n]*\*[^"\n]*"', body):
                hit("AVD-AWS-0057", b)
        elif t in ("aws_lb", "aws_alb"):
            if not is_true(body, "internal"):
                hit("AVD-AWS-0053", b)
            kind = (attr(body, "load_balancer_type") or '"application"').strip('"')
            if kind == "application" and not is_true(body, "drop_invalid_header_fields"):
                hit("AVD-AWS-0052", b)
        elif t in ("aws_lb_listener", "aws_alb_listener"):
            proto = (attr(top, "protocol") or '"HTTP"').strip('"').upper()
            if proto == "HTTP" and not re.search(r'type\s*=\s*"redirect"', body):
                hit("AVD-AWS-0054", b)
        elif t == "aws_db_instance":
            if not is_true(body, "storage_encrypted"):
                hit("AVD-AWS-0080", b)
            keep = attr(body, "backup_retention_period")
            if keep is None or keep.strip('"') in ("0", "1"):
                hit("AVD-AWS-0077", b)
            if not is_true(body, "deletion_protection"):
                hit("AVD-AWS-0177", b)
            if not is_true(body, "iam_database_authentication_enabled"):
                hit("AVD-AWS-0176", b)
            if not is_true(body, "performance_insights_enabled"):
                hit("AVD-AWS-0133", b)
        elif t == "aws_ecr_repository":
            if not any(is_true(x, "scan_on_push")
                       for x in sub_blocks(body, "image_scanning_configuration")):
                hit("AVD-AWS-0030", b)
            if (attr(body, "image_tag_mutability") or "").strip('"') != "IMMUTABLE":
                hit("AVD-AWS-0031", b)
            if not any("kms" in x.lower() for x in sub_blocks(body, "encryption_configuration")):
                hit("AVD-AWS-0033", b)
        elif t == "aws_ecs_cluster":
            if not re.search(r'containerInsights"?[\s\S]{0,80}?"enabled"', body):
                hit("AVD-AWS-0034", b)
    return found


def predict(code: str) -> dict:
    findings = scan(code)
    return {"verdict": int(bool(findings)), "rules": sorted({f.rule_id for f in findings}),
            "findings": [f.to_dict() for f in findings]}
