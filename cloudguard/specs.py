"""Which IAM dataset a run is about: the synthetic one (11 tags) or the real one (1 label)."""
from __future__ import annotations

from dataclasses import dataclass

from . import config as C


@dataclass(frozen=True)
class IamSpec:
    name: str                  # value of "task" in result files
    prefix: str                # result key prefix, e.g. iam_codebert / iamreal_codebert
    tags: tuple                # per-flaw labels (empty for the real data)
    folder: str                # artifacts/<folder>/
    verdict_word: str          # what the positive class is called in prompts
    description: str

    @property
    def labels(self) -> list[str]:
        return ["misconfigured" if self.tags else "wildcard"] + list(self.tags)

    def load(self) -> dict:
        """{'train': [...], 'val': [...], 'test': [...], 'ood': [...]}"""
        if self.name == "iam":
            from . import iam_data as D
            sp = D.load_splits()
            ood = D.load_ood() if C.IAM_OOD.exists() else []
            return {**sp, "ood": ood}
        from . import real_iam
        return {**real_iam.load_real_splits(), "ood": []}


SYNTHETIC = IamSpec("iam", "iam", tuple(C.IAM_VULNS), "iam", "misconfigured",
                    "Synthetic IAM policies (Mendeley Data), 11 vulnerability tags")
REAL = IamSpec("iam_real", "iamreal", (), "iam_real", "wildcard",
               "Real IAM policies from GitHub Terraform repos, labelled by the tfsec wildcard rule")
SPECS = {"synthetic": SYNTHETIC, "real": REAL}
