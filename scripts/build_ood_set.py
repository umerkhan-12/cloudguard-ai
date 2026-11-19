"""Build data/ood/iam_challenge.json - a small hand-written challenge set.

These 40 policies follow real-world AWS patterns (documentation examples,
managed-policy shapes, well-known bad practices) and deliberately do NOT follow
the templates of the training dataset: other services, other formatting,
partial wildcards, trust policies without a Resource element, and so on.

Purpose: check whether a model trained on synthetic templates still works on
policies written by a person.  It was written by the project author AFTER the
rule engine was frozen, it is small, and it is illustrative - not a benchmark.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "ood" / "iam_challenge.json"
ACCT = "111122223333"


def ctx(env="dev", entity="role", mfa=True, inline=False):
    return {"AccountId": ACCT, "Environment": env, "MFAEnabled": mfa, "AccessKeyAgeDays": 60,
            "LastUsedDays": 5, "PolicyType": "inline" if inline else "managed", "entity_type": entity}


def st(effect="Allow", **kw):
    return {"Effect": effect, **kw}


P = []


def add(name, label, tags, stmts, note, **c):
    context = ctx(**c)
    P.append({
        "profile_id": f"ood-{len(P) + 1:02d}", "entity_name": name,
        "entity_type": context.pop("entity_type"), "context": context,
        "policy_document": {"Version": "2012-10-17", "Statement": stmts},
        "label": label, "label_text": "misconfigured" if label else "compliant",
        "vulnerabilities": sorted(tags), "note": note,
    })


# ----------------------------- compliant -----------------------------------
add("s3-reports-reader", 0, [], [
    st(Action=["s3:GetObject"], Resource="arn:aws:s3:::acme-reports/finance/*"),
    st(Action="s3:ListBucket", Resource="arn:aws:s3:::acme-reports",
       Condition={"StringLike": {"s3:prefix": ["finance/*"]}})],
    "Read-only access to one prefix of one bucket.")
add("ec2-inventory", 0, [], [
    st(Action=["ec2:DescribeInstances", "ec2:DescribeImages", "ec2:DescribeTags"], Resource="*")],
    "Describe* calls do not support resource-level permissions, so '*' is required.")
add("orders-table-app", 0, [], [
    st(Action=["dynamodb:GetItem", "dynamodb:Query", "dynamodb:PutItem", "dynamodb:UpdateItem"],
       Resource=[f"arn:aws:dynamodb:eu-west-1:{ACCT}:table/orders",
                 f"arn:aws:dynamodb:eu-west-1:{ACCT}:table/orders/index/*"])],
    "CRUD on a single table and its indexes.")
add("lambda-basic-execution", 0, [], [
    st(Action=["logs:CreateLogStream", "logs:PutLogEvents"],
       Resource=f"arn:aws:logs:us-east-1:{ACCT}:log-group:/aws/lambda/resize-image:*")],
    "Standard Lambda logging role scoped to its own log group.")
add("kms-via-s3", 0, [], [
    st(Action=["kms:Decrypt", "kms:GenerateDataKey"],
       Resource=f"arn:aws:kms:us-east-1:{ACCT}:key/1234abcd-12ab-34cd-56ef-1234567890ab",
       Condition={"StringEquals": {"kms:ViaService": "s3.us-east-1.amazonaws.com"}})],
    "One key, usable only through S3.", env="prod")
add("queue-worker", 0, [], [
    st(Action=["sqs:ReceiveMessage", "sqs:DeleteMessage", "sqs:GetQueueAttributes"],
       Resource=f"arn:aws:sqs:us-east-1:{ACCT}:image-jobs")],
    "Worker consuming a single queue.")
add("app-secrets-reader", 0, [], [
    st(Action="secretsmanager:GetSecretValue",
       Resource=f"arn:aws:secretsmanager:us-east-1:{ACCT}:secret:prod/payments/*")],
    "Reads only the secrets under one path.", env="prod")
add("vendor-audit-trust", 0, [], [
    st(Principal={"AWS": "arn:aws:iam::444455556666:root"}, Action="sts:AssumeRole",
       Condition={"StringEquals": {"sts:ExternalId": "audit-7f3a91"}})],
    "Cross-account trust protected by an ExternalId.")
add("org-shared-bucket", 0, [], [
    st(Principal="*", Action="s3:GetObject", Resource="arn:aws:s3:::acme-shared-artifacts/*",
       Condition={"StringEquals": {"aws:PrincipalOrgID": "o-a1b2c3d4e5"}})],
    "Principal '*' but restricted to the organisation - not public.")
add("region-guardrail", 0, [], [
    st("Deny", NotAction=["iam:*", "sts:*", "cloudfront:*", "route53:*", "support:*"], Resource="*",
       Condition={"StringNotEquals": {"aws:RequestedRegion": ["eu-west-1", "eu-central-1"]}})],
    "A Deny guardrail: NotAction and '*' here only reduce access.", env="prod")
add("encrypted-uploader", 0, [], [
    st(Action="s3:PutObject", Resource="arn:aws:s3:::acme-uploads/*",
       Condition={"StringEquals": {"s3:x-amz-server-side-encryption": "aws:kms"}})],
    "Uploads must be KMS-encrypted.")
add("ecs-deployer", 0, [], [
    st(Action="iam:PassRole", Resource=f"arn:aws:iam::{ACCT}:role/ecsTaskExecutionRole",
       Condition={"StringEquals": {"iam:PassedToService": "ecs-tasks.amazonaws.com"}}),
    st(Action=["ecs:UpdateService", "ecs:DescribeServices"],
       Resource=f"arn:aws:ecs:us-east-1:{ACCT}:service/web/api")],
    "PassRole limited to one role and one service.", env="prod")
add("prod-archive-cleaner", 0, [], [
    st(Action=["s3:DeleteObject"], Resource="arn:aws:s3:::acme-archive/tmp/*",
       Condition={"Bool": {"aws:MultiFactorAuthPresent": "true"}})],
    "Destructive action in prod, guarded by MFA.", env="prod", entity="user")
add("alerts-publisher", 0, [], [
    st(Action="sns:Publish", Resource=f"arn:aws:sns:us-east-1:{ACCT}:ops-alerts")],
    "Publish to one topic.")
add("metrics-dashboard", 0, [], [
    st(Action=["cloudwatch:GetMetricData", "cloudwatch:ListMetrics", "cloudwatch:DescribeAlarms"],
       Resource="*")],
    "CloudWatch read APIs only accept Resource '*'.")
add("self-service-credentials", 0, [], [
    st(Action=["iam:ChangePassword", "iam:CreateAccessKey", "iam:DeleteAccessKey", "iam:ListAccessKeys"],
       Resource="arn:aws:iam::*:user/${aws:username}")],
    "AWS-documented pattern: users manage only their own credentials.", entity="user")
add("ecr-pull", 0, [], [
    st(Action="ecr:GetAuthorizationToken", Resource="*"),
    st(Action=["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"],
       Resource=f"arn:aws:ecr:us-east-1:{ACCT}:repository/web-api")],
    "GetAuthorizationToken only accepts '*'; pulls are scoped to one repository.")
add("force-mfa", 0, [], [
    st("Deny", NotAction=["iam:ChangePassword", "iam:ListMFADevices", "iam:EnableMFADevice",
                          "sts:GetSessionToken"], Resource="*",
       Condition={"BoolIfExists": {"aws:MultiFactorAuthPresent": "false"}})],
    "AWS-documented 'deny everything without MFA' policy.", entity="user")
add("workflow-starter", 0, [], [
    st(Action=["states:StartExecution"],
       Resource=f"arn:aws:states:us-east-1:{ACCT}:stateMachine:nightly-etl")],
    "Starts one state machine.")
add("db-connect", 0, [], [
    st(Action="rds-db:connect",
       Resource=f"arn:aws:rds-db:us-east-1:{ACCT}:dbuser:db-ABCDEFGHIJKL01234/report_ro")],
    "IAM database authentication as one read-only DB user.", env="prod")

# ---------------------------- misconfigured --------------------------------
add("legacy-admin", 1, ["full_admin", "wildcard_action", "wildcard_resource"], [
    st(Action="*", Resource="*")],
    "AdministratorAccess in all but name.", env="prod", entity="user")
add("power-user", 1, ["notaction_allow", "wildcard_resource"], [
    st(NotAction=["iam:*", "organizations:*", "account:*"], Resource="*")],
    "PowerUser shape: everything except three services.")
add("s3-everything", 1, ["wildcard_action", "wildcard_resource"], [
    st(Action="s3:*", Resource="*")],
    "Every S3 action on every bucket.")
add("public-website-bucket", 1, ["public_principal"], [
    st(Principal="*", Action="s3:GetObject", Resource="arn:aws:s3:::acme-customer-exports/*")],
    "Bucket policy readable by the whole internet.", env="prod")
add("public-dropbox", 1, ["public_principal", "missing_encryption"], [
    st(Principal={"AWS": "*"}, Action=["s3:PutObject", "s3:GetObject"],
       Resource="arn:aws:s3:::acme-dropbox/*")],
    "Anyone can read and write objects.")
add("ec2-launcher", 1, ["passrole_wildcard", "wildcard_resource"], [
    st(Action=["iam:PassRole", "ec2:RunInstances"], Resource="*")],
    "Classic escalation path: launch an instance with any role.")
add("policy-editor", 1, ["privilege_escalation", "wildcard_resource"], [
    st(Action=["iam:CreatePolicyVersion", "iam:SetDefaultPolicyVersion"], Resource="*")],
    "Can rewrite any managed policy, including its own.")
add("helpdesk", 1, ["privilege_escalation", "wildcard_resource"], [
    st(Action=["iam:ListUsers", "iam:AttachUserPolicy"], Resource="*")],
    "Can attach AdministratorAccess to any user.", entity="user")
add("vendor-trust-open", 1, ["cross_account_no_externalid"], [
    st(Principal={"AWS": "arn:aws:iam::999988887777:root"}, Action="sts:AssumeRole")],
    "Third-party account trusted with no ExternalId (confused deputy).", env="prod")
add("raw-uploader", 1, ["missing_encryption"], [
    st(Action=["s3:PutObject", "s3:AbortMultipartUpload"], Resource="arn:aws:s3:::acme-raw-data/*")],
    "Uploads allowed with no encryption requirement.")
add("prod-bucket-janitor", 1, ["no_mfa_on_privileged", "no_condition_constraints"], [
    st(Action=["s3:DeleteObject", "s3:DeleteBucket"], Resource=["arn:aws:s3:::acme-prod-data",
                                                                 "arn:aws:s3:::acme-prod-data/*"])],
    "Can delete a production bucket with no MFA or any other condition.", env="prod", entity="user")
add("ec2-everything", 1, ["wildcard_action", "wildcard_resource"], [
    st(Action=["ec2:*"], Resource=["*"])],
    "Every EC2 action everywhere.", env="prod")
add("lambda-wide", 1, ["wildcard_action"], [
    st(Action="lambda:*", Resource=f"arn:aws:lambda:us-east-1:{ACCT}:function:*")],
    "Every Lambda action on every function.")
add("iam-everything", 1, ["wildcard_action", "wildcard_resource"], [
    st(Action="iam:*", Resource="*")],
    "Full IAM control = full account control.")
add("hidden-star", 1, ["full_admin", "wildcard_action", "wildcard_resource"], [
    st(Action=["s3:GetObject", "logs:PutLogEvents", "*"], Resource="*")],
    "A '*' buried in an otherwise innocent action list.")
add("orders-table-wide", 1, ["wildcard_action"], [
    st(Action="dynamodb:*", Resource=f"arn:aws:dynamodb:eu-west-1:{ACCT}:table/*")],
    "Every DynamoDB action on every table.", env="prod")
add("kms-everything", 1, ["wildcard_action", "wildcard_resource"], [
    st(Action="kms:*", Resource="*")],
    "Can use, re-policy and schedule deletion of every key.", env="prod")
add("role-hopper", 1, ["wildcard_resource"], [
    st(Action="sts:AssumeRole", Resource="*")],
    "Can assume any role that trusts the account.")
add("all-secrets", 1, ["wildcard_resource"], [
    st(Action=["secretsmanager:GetSecretValue"], Resource="*")],
    "Reads every secret in the account.", env="prod")
add("partial-wildcards", 1, ["wildcard_action", "wildcard_resource"], [
    st(Action=["s3:Put*", "s3:Delete*"], Resource="arn:aws:s3:::*")],
    "Partial wildcards: no bare '*' anywhere, yet it covers every bucket.")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({
    "description": "Hand-written IAM challenge set (20 compliant, 20 misconfigured). "
                   "Written by the project author; illustrative, not a benchmark.",
    "policies": P}, indent=1))
print(f"wrote {len(P)} policies -> {OUT}")
