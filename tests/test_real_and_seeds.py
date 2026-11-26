"""Tests for the real-IAM harvesting, the HCL value parser and seed aggregation."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from cloudguard import config as C
from cloudguard import iam_data as D
from cloudguard import real_iam as R
from cloudguard import seeds
from cloudguard.hcl_value import REF, HclError, parse_value
from cloudguard.train_encoder import boost_indices


# --------------------------------------------------------------- HCL values
def test_parse_list_with_references_and_interpolation():
    v = parse_value('["s3:GetObject", aws_s3_bucket.b.arn, "${var.bucket}/*"]')
    assert v == ["s3:GetObject", REF, f"{REF}/*"]


def test_parse_jsonencode_object():
    v = parse_value('jsonencode({\n Version = "2012-10-17"\n Statement = [{\n Effect = "Allow"\n'
                    ' Action = ["ec2:Describe*"]\n Resource = "*"\n }]\n})')
    assert v["__json__"]["Statement"][0]["Resource"] == "*"


def test_parse_conditional_expression_is_opaque():
    assert parse_value('{ a = var.x ? "y" : "z", b = 1 }') == {"a": REF, "b": 1}


def test_unparseable_input_raises():
    with pytest.raises(HclError):
        parse_value("[")


# --------------------------------------------------------------- extraction
HEREDOC = '''
resource "aws_iam_policy" "p" {
  name   = "p"
  policy = <<EOF
{"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": "s3:*", "Resource": "*"}]}
EOF
}
'''
DATADOC = '''
data "aws_iam_policy_document" "d" {
  statement {
    effect    = "Allow"
    actions   = ["logs:PutLogEvents"]
    resources = ["arn:aws:logs:us-east-1:111122223333:log-group:x:*"]
  }
}
resource "aws_iam_policy" "p" {
  policy = data.aws_iam_policy_document.d.json
}
'''
ORPHAN_AND_FILE = '''
data "aws_iam_policy_document" "unused" {
  statement {
    actions   = ["*"]
    resources = ["*"]
  }
}
resource "aws_iam_policy" "p" {
  policy = file("policy.json")
}
'''


def test_extract_heredoc_policy():
    ex = R.extract_policies(HEREDOC)
    assert [p["source"] for p in ex["policies"]] == ["heredoc"]
    stmt = ex["policies"][0]["policy"]["Statement"][0]
    assert stmt["Action"] == ["s3:*"] and stmt["Resource"] == ["*"]       # normalised to lists


def test_extract_referenced_data_document():
    ex = R.extract_policies(DATADOC)
    assert ex["policies"][0]["source"] == "datadoc" and ex["orphans"] == 0
    assert ex["policies"][0]["policy"]["Statement"][0]["Action"] == ["logs:PutLogEvents"]


def test_orphans_and_unreadable_sources_are_counted():
    ex = R.extract_policies(ORPHAN_AND_FILE)
    assert ex["policies"] == [] and ex["unparsed"] == 1 and ex["orphans"] == 1


def test_source_cannot_be_read_from_the_representation():
    a = R.extract_policies(HEREDOC)["policies"][0]["policy"]
    jsonenc = '''
resource "aws_iam_policy" "p" {
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{ Effect = "Allow", Action = "s3:*", Resource = ["*"] }]
  })
}
'''
    b = R.extract_policies(jsonenc)["policies"][0]["policy"]
    assert D.policy_hash(a) == D.policy_hash(b)


def test_tfsec_like_variants():
    pol = {"Statement": [{"Effect": "Allow", "Action": ["s3:GetObject"], "Resource": ["arn:aws:s3:::b/*"]}]}
    assert R.tfsec_like(pol, "star") == 0 and R.tfsec_like(pol, "any") == 1
    assert R.tfsec_like({"Statement": [{"Effect": "Deny", "Action": "*", "Resource": "*"}]}) == 0


# ------------------------------------------------------- label attribution
def _frame(*items):
    return pd.DataFrame({"tf_code": [c for c, _ in items], "rules": [r for _, r in items]})


TWO_POLICIES = HEREDOC + HEREDOC.replace('"p"', '"q"').replace("s3:*", "ec2:*")


def test_label_attribution_rules():
    frames = {"train": _frame(
        (HEREDOC, [R.WILDCARD_RULE]),                      # one policy, flagged  -> positive
        (TWO_POLICIES, [R.WILDCARD_RULE]),                 # two policies, flagged -> dropped
        (DATADOC, []),                                     # clean file -> negative
        (ORPHAN_AND_FILE, [R.WILDCARD_RULE]),              # nothing parseable -> nothing
    )}
    raw, stats = R.harvest(frames)
    assert sorted(r["label"] for r in raw) == [0, 1]
    assert stats["dropped_ambiguous_positive"] == 2


def test_conflicting_duplicates_are_dropped():
    pol = R.extract_policies(HEREDOC)["policies"][0]["policy"]
    raw = [{"policy": pol, "label": 1, "source": "heredoc", "origin": "train"},
           {"policy": pol, "label": 0, "source": "heredoc", "origin": "eval"}]
    records, stats = R.build_records(raw)
    assert records == [] and stats["label_conflicts_dropped"] == 1


def test_split_keeps_shapes_together():
    recs = []
    for i in range(60):
        pol = {"Statement": [{"Effect": "Allow", "Action": [f"svc{i % 12}:Get"], "Resource": [f"arn:aws:s3:::b{i}"]}]}
        recs.append({"profile_id": f"r{i}", "policy_document": pol, "label": i % 2, "shape": R.shape_signature(pol)})
    assign = R.make_splits(recs)
    by_shape: dict[str, set] = {}
    for r in recs:
        by_shape.setdefault(r["shape"], set()).add(assign[r["profile_id"]])
    assert all(len(v) == 1 for v in by_shape.values())
    assert {"train", "val", "test"} <= set(assign.values())


# --------------------------------------------------------------- training
def test_rare_boost_repeats_rare_rows_only():
    Y = np.zeros((20, 2), dtype=int)
    Y[:2, 0] = 1                      # tag 0 is rare (10%)
    Y[2:12, 1] = 1                    # tag 1 is common (50%)
    idx = boost_indices(Y, factor=4, rare_below=0.05)
    assert len(idx) == 20             # nothing is rare enough at the 5% line
    idx = boost_indices(Y, factor=4, rare_below=0.15)
    assert (idx == 0).sum() == 4 and (idx == 5).sum() == 1
    assert len(boost_indices(Y, factor=1)) == 20


def _fake_run(macro_f1: float, verdicts: dict) -> dict:
    b = {"precision": 0.9, "recall": 0.8, "f1": 0.85, "macro_f1": macro_f1, "accuracy": 0.9,
         "confusion": {"tn": 10, "fp": 1, "fn": 2, "tp": 7}, "macro_f1_ci95": [0.8, 0.9], "n": 20}
    return {"key": "x", "task": "iam", "system": "s", "family": "neural", "binary": {"test": b},
            "test_predictions": {k: {"verdict": v, "score": 0.6, "tags": []} for k, v in verdicts.items()},
            "meta": {"train_seconds": 10.0}}


def test_seed_aggregation(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RESULTS", tmp_path)
    monkeypatch.setattr(seeds, "SEED_DIR", tmp_path / "seeds")
    (tmp_path / "seeds").mkdir()
    for s, (f1, v) in enumerate([(0.90, {"a": 1, "b": 0}), (0.94, {"a": 1, "b": 1}), (0.92, {"a": 0, "b": 1})]):
        (tmp_path / "seeds" / f"demo_s{s}.json").write_text(json.dumps(_fake_run(f1, v)))
    res = seeds.aggregate("demo")
    b = res["binary"]["test"]
    assert b["macro_f1"] == pytest.approx(0.92) and b["macro_f1_std"] == pytest.approx(np.std([0.90, 0.94, 0.92]))
    assert res["meta"]["n_seeds"] == 3 and res["meta"]["train_seconds_total"] == 30.0
    assert res["test_predictions"]["a"]["verdict"] == 1 and res["test_predictions"]["b"]["verdict"] == 1
    assert (tmp_path / "demo.json").exists()


def test_single_run_keeps_its_bootstrap_interval(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RESULTS", tmp_path)
    monkeypatch.setattr(seeds, "SEED_DIR", tmp_path / "seeds")
    (tmp_path / "seeds").mkdir()
    (tmp_path / "seeds" / "solo_s0.json").write_text(json.dumps(_fake_run(0.91, {"a": 1})))
    res = seeds.aggregate("solo")
    assert res["binary"]["test"]["macro_f1_ci95"] == [0.8, 0.9]          # not collapsed to [m, m]
    assert res["meta"]["ci_kind"] == "95% bootstrap interval" and res["meta"]["n_seeds"] == 1
