"""Unit tests for the deterministic parts.   Run:  python -m pytest tests -q"""
from __future__ import annotations

import numpy as np

from cloudguard import config as C
from cloudguard import iam_data as D
from cloudguard import iam_features as F
from cloudguard import iam_rules, tf_rules
from cloudguard.textmodel import LinearTextModel
from cloudguard.train_lora import parse_answer

PROD = {"environment": "prod", "entity_type": "role", "mfa_enabled": True, "account_id": "111122223333"}
DEV = {**PROD, "environment": "dev"}


def policy(*stmts):
    return {"Version": "2012-10-17", "Statement": list(stmts)}


def tags(p, ctx=DEV):
    return set(iam_rules.predict(p, ctx)["tags"])


# ------------------------------------------------------------------ IAM rules
def test_full_admin_is_flagged():
    t = tags(policy({"Effect": "Allow", "Action": "*", "Resource": "*"}))
    assert {"full_admin", "wildcard_action", "wildcard_resource"} <= t


def test_deny_with_wildcards_is_not_flagged():
    p = policy({"Effect": "Deny", "Action": "s3:*", "Resource": "*",
                "Condition": {"Bool": {"aws:SecureTransport": "false"}}})
    assert iam_rules.predict(p, DEV)["verdict"] == 0
    assert iam_rules.naive_predict(p)["verdict"] == 1      # the naive rule falls for it


def test_describe_only_on_star_is_allowed():
    p = policy({"Effect": "Allow", "Action": ["ec2:DescribeInstances", "ec2:DescribeTags"],
                "Resource": "*"})
    assert iam_rules.predict(p, DEV)["verdict"] == 0


def test_public_principal_needs_no_condition():
    open_stmt = {"Effect": "Allow", "Principal": "*", "Action": "s3:GetObject",
                 "Resource": "arn:aws:s3:::b/*"}
    assert "public_principal" in tags(policy(open_stmt))
    guarded = {**open_stmt, "Condition": {"StringEquals": {"aws:PrincipalOrgID": "o-1"}}}
    assert "public_principal" not in tags(policy(guarded))


def test_cross_account_externalid():
    trust = {"Effect": "Allow", "Principal": {"AWS": "arn:aws:iam::999988887777:root"},
             "Action": "sts:AssumeRole"}
    assert "cross_account_no_externalid" in tags(policy(trust))
    safe = {**trust, "Condition": {"StringEquals": {"sts:ExternalId": "abc"}}}
    assert "cross_account_no_externalid" not in tags(policy(safe))


def test_mfa_rule_depends_on_environment():
    p = policy({"Effect": "Allow", "Action": ["s3:DeleteObject"], "Resource": "arn:aws:s3:::b/*"})
    assert "no_mfa_on_privileged" in tags(p, PROD)
    assert "no_mfa_on_privileged" not in tags(p, DEV)


def test_risk_score_orders_by_severity():
    admin = iam_rules.predict(policy({"Effect": "Allow", "Action": "*", "Resource": "*"}), DEV)
    mild = iam_rules.predict(policy({"Effect": "Allow", "Action": "s3:PutObject",
                                     "Resource": "arn:aws:s3:::b/*"}), DEV)
    assert admin["score"] > mild["score"] > 0


# ----------------------------------------------------------------- data hygiene
def test_sid_is_removed_and_order_is_canonical():
    a = policy({"Sid": "AdminAccess", "Effect": "Allow", "Action": "*", "Resource": "*"},
               {"Sid": "X1", "Effect": "Allow", "Action": "s3:GetObject", "Resource": "arn:aws:s3:::b/*"})
    b = policy(a["Statement"][1], a["Statement"][0])
    assert "AdminAccess" not in D.policy_to_text(a)
    assert D.policy_to_text(a) == D.policy_to_text(b)
    assert D.policy_hash(a) == D.policy_hash(b)


def test_no_policy_is_shared_between_train_and_test():
    if not C.IAM_JSON.exists():
        return
    sp = D.load_splits()
    train = {D.policy_hash(r["policy_document"]) for r in sp["train"]}
    held_out = {D.policy_hash(r["policy_document"]) for r in sp["val"] + sp["test"]}
    assert not train & held_out


def test_feature_vector_shape():
    x = F.feature_vector(policy({"Effect": "Allow", "Action": "s3:*", "Resource": "*"}), DEV)
    assert x.shape == (len(F.FEATURE_NAMES),)
    assert x[F.FEATURE_NAMES.index("allow_service_wildcards")] == 1


# ------------------------------------------------------------ Terraform rules
OPEN_SG = '''
resource "aws_security_group" "web" {
  name = "web"
  ingress {
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }
}
'''
HARDENED_BUCKET = '''
resource "aws_s3_bucket" "b" {
  bucket = "x"
  logging { target_bucket = "logs" }
  versioning { enabled = true }
  server_side_encryption_configuration {
    rule {
      apply_server_side_encryption_by_default {
        sse_algorithm     = "aws:kms"
        kms_master_key_id = "arn:aws:kms:us-east-1:111122223333:key/abc"
      }
    }
  }
}
resource "aws_s3_bucket_public_access_block" "b" {
  bucket                  = aws_s3_bucket.b.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}
'''


def test_open_security_group():
    rules = set(tf_rules.predict(OPEN_SG)["rules"])
    assert {"AVD-AWS-0107", "AVD-AWS-0124", "AVD-AWS-0099"} <= rules
    assert "AVD-AWS-0104" not in rules


def test_hardened_bucket_is_clean():
    assert tf_rules.predict(HARDENED_BUCKET)["rules"] == []


def test_bare_bucket_is_flagged():
    rules = set(tf_rules.predict('resource "aws_s3_bucket" "b" {\n  bucket = "x"\n}\n')["rules"])
    assert {"AVD-AWS-0088", "AVD-AWS-0089", "AVD-AWS-0090", "AVD-AWS-0094"} <= rules


def test_comments_are_ignored():
    code = '# resource "aws_s3_bucket" "b" {\n#   bucket = "x"\n# }\n'
    assert tf_rules.predict(code)["rules"] == []


# ----------------------------------------------------------------- utilities
def test_parse_answer():
    assert parse_answer('ok {"verdict": "misconfigured", "vulnerabilities": ["full_admin", "x"]}') \
        == (1, ["full_admin"])
    assert parse_answer('{"verdict": "compliant", "vulnerabilities": []}') == (0, [])
    assert parse_answer("The policy is compliant.") == (0, [])


def test_text_model_roundtrip(tmp_path):
    texts = ["allow s3:* resource *", "allow s3:GetObject bucket", "allow iam:* resource *",
             "deny s3:* resource *", "allow ec2:DescribeInstances", "allow * resource *"] * 3
    y = np.array([[1], [0], [1], [0], [0], [1]] * 3)
    m = LinearTextModel(["risky"], min_df=1).fit(texts, y)
    m.save(tmp_path)
    again = LinearTextModel.load(tmp_path)
    assert np.allclose(m.predict_proba(texts), again.predict_proba(texts), atol=1e-5)
