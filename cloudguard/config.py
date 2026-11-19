"""Central paths, constants and label vocabularies."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"

SEED = 42

# ----------------------------------------------------------------------------
# Dataset 1: AWS IAM Policy Configuration Profiles (Mendeley Data, CC BY 4.0)
# DOI 10.17632/3pddspdv4v.1
# ----------------------------------------------------------------------------
IAM_DIR = RAW / "mendeley_iam"
IAM_JSON = IAM_DIR / "01_iam_dataset.json"
IAM_CSV = IAM_DIR / "02_iam_dataset.csv"
_MENDELEY = "https://data.mendeley.com/public-files/datasets/3pddspdv4v/files"
IAM_URLS = {
    IAM_JSON: f"{_MENDELEY}/c1b710ce-36bf-4e88-a131-e6a94072f498/file_downloaded",
    IAM_CSV: f"{_MENDELEY}/13e118ce-6fb9-4a42-9f4a-2f3f01f98281/file_downloaded",
}
IAM_SHA256 = {
    IAM_JSON: "c15d71c17c9bdbb3ec71980358c4779e1aeb9e8975ebd7150cce6ef5c2123db6",
    IAM_CSV: "d887620d29a76c6947bca3f737825f6dc4cd7b32131d4f2db832e11bd00a912c",
}
IAM_SPLITS = PROCESSED / "iam_splits.json"
IAM_OOD = DATA / "ood" / "iam_challenge.json"

# The 11 vulnerability tags annotated in the dataset (fixed order = label index).
IAM_VULNS = [
    "full_admin",
    "wildcard_action",
    "wildcard_resource",
    "public_principal",
    "passrole_wildcard",
    "privilege_escalation",
    "notaction_allow",
    "missing_encryption",
    "no_mfa_on_privileged",
    "cross_account_no_externalid",
    "no_condition_constraints",
]
# Multi-task label vector used by neural models: [misconfigured] + 11 tags.
IAM_LABELS = ["misconfigured"] + IAM_VULNS

IAM_VULN_INFO = {
    "full_admin": ("Full administrator access",
                   "Allow on Action '*' and Resource '*' grants every permission in the account."),
    "wildcard_action": ("Wildcard action",
                        "Allow uses '*' or 'service:*', granting every operation of a service."),
    "wildcard_resource": ("Wildcard resource",
                          "Allow applies to Resource '*' instead of specific ARNs."),
    "public_principal": ("Public principal",
                         "Principal '*' lets anyone on the internet use this statement."),
    "passrole_wildcard": ("Unrestricted iam:PassRole",
                          "iam:PassRole on '*' lets the entity hand any role to a service."),
    "privilege_escalation": ("Privilege-escalation actions",
                             "IAM write actions let the entity grant itself more permissions."),
    "notaction_allow": ("Allow with NotAction",
                        "Allow + NotAction grants everything except a short list."),
    "missing_encryption": ("Missing encryption enforcement",
                           "s3:PutObject is allowed without requiring server-side encryption."),
    "no_mfa_on_privileged": ("No MFA on privileged operations",
                             "Destructive actions are allowed without an MFA condition."),
    "cross_account_no_externalid": ("Cross-account trust without ExternalId",
                                    "Another account can assume this role with no ExternalId check."),
    "no_condition_constraints": ("Guardrail conditions removed",
                                 "Broad access with no Condition block at all."),
}

# ----------------------------------------------------------------------------
# Dataset 2: IaC Violation Detection (ManassehV2/IaC_Violation_Detection)
# Terraform snippets labelled with the scanner rule IDs they violate.
# ----------------------------------------------------------------------------
TF_DIR = RAW / "iac_violation"
TF_TRAIN = TF_DIR / "aws_train.csv"
TF_EVAL = TF_DIR / "aws_eval.csv"
TF_GOLD = TF_DIR / "aws_gold.csv"
_LFS = "https://media.githubusercontent.com/media/ManassehV2/IaC_Violation_Detection/HEAD/dataset"
TF_URLS = {
    TF_TRAIN: f"{_LFS}/aws_train.csv",
    TF_EVAL: f"{_LFS}/aws_eval.csv",
    TF_GOLD: f"{_LFS}/aws_gold.csv",
}
TF_TOP_K = 30          # number of most frequent rule IDs the models learn
TF_ANY = "any_violation"

# Official titles (Aqua Vulnerability Database) for the rule IDs we display.
TF_RULE_INFO = {
    "AVD-AWS-0057": ("IAM", "No policy wildcards"),
    "AVD-AWS-0104": ("EC2", "No public egress security group rule"),
    "AVD-AWS-0124": ("EC2", "Add description to security group rule"),
    "AVD-AWS-0123": ("IAM", "Enforce group MFA"),
    "AVD-AWS-0107": ("EC2", "No public ingress security group rule"),
    "AVD-AWS-0028": ("EC2", "Enforce HTTP token IMDS (IMDSv2)"),
    "AVD-AWS-0131": ("EC2", "Enable at-rest encryption of block devices"),
    "AVD-AWS-0178": ("EC2", "Require VPC flow logs for all VPCs"),
    "AVD-AWS-0040": ("EKS", "No public cluster access"),
    "AVD-AWS-0041": ("EKS", "No public cluster access to CIDR"),
    "AVD-AWS-0039": ("EKS", "Encrypt Kubernetes secrets"),
    "AVD-AWS-0089": ("S3", "Enable bucket logging"),
    "AVD-AWS-0132": ("S3", "Encrypt with a customer-managed key"),
    "AVD-AWS-0093": ("S3", "No public buckets (restrict_public_buckets)"),
    "AVD-AWS-0087": ("S3", "Block public policy"),
    "AVD-AWS-0090": ("S3", "Enable versioning"),
    "AVD-AWS-0086": ("S3", "Block public ACLs"),
    "AVD-AWS-0094": ("S3", "Specify a public access block"),
    "AVD-AWS-0091": ("S3", "Ignore public ACLs"),
    "AVD-AWS-0017": ("CloudWatch", "Log group customer-managed key"),
    "AVD-AWS-0164": ("EC2", "No public IP on subnet"),
    "AVD-AWS-0066": ("Lambda", "Enable tracing"),
    "AVD-AWS-0099": ("EC2", "Add description to security group"),
    "AVD-AWS-0088": ("S3", "Enable bucket encryption"),
    "AVD-AWS-0053": ("ELB", "Load balancer not public"),
    "AVD-AWS-0133": ("RDS", "Enable Performance Insights"),
    "AVD-AWS-0052": ("ELB", "Drop invalid headers"),
    "AVD-AWS-0130": ("EC2", "Enforce IMDSv2 on launch config/template"),
    "AVD-AWS-0080": ("RDS", "Encrypt instance storage"),
    "AVD-AWS-0077": ("RDS", "Specify backup retention"),
    "AVD-AWS-0177": ("RDS", "Enable deletion protection"),
    "AVD-AWS-0033": ("ECR", "Repository customer-managed key"),
    "AVD-AWS-0176": ("RDS", "Enable IAM authentication"),
    "AVD-AWS-0031": ("ECR", "Enforce immutable image tags"),
    "AVD-AWS-0034": ("ECS", "Enable Container Insights"),
    "AVD-AWS-0054": ("ELB", "HTTP not used on listener"),
    "AVD-AWS-0030": ("ECR", "Enable image scan on push"),
}


def rule_title(rule_id: str) -> str:
    svc, title = TF_RULE_INFO.get(rule_id, ("", ""))
    return f"{svc}: {title}" if title else rule_id


def ensure_dirs() -> None:
    for p in (PROCESSED, ARTIFACTS / "iam", ARTIFACTS / "terraform", RESULTS):
        p.mkdir(parents=True, exist_ok=True)
