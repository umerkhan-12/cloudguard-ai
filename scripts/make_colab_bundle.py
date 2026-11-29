"""Create cloudguard_colab.zip - the small code bundle you upload to Colab.

    python scripts/make_colab_bundle.py

Contains the ``cloudguard`` package, the fixed train/val/test split and the
challenge set.  Datasets are NOT included; the notebook downloads them.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "cloudguard_colab.zip"
INCLUDE = [*sorted((ROOT / "cloudguard").glob("*.py")),
           ROOT / "data" / "processed" / "iam_splits.json",
           ROOT / "data" / "ood" / "iam_challenge.json",
           ROOT / "requirements.txt", ROOT / "requirements-train.txt"]

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for path in INCLUDE:
        if path.exists():
            z.write(path, path.relative_to(ROOT).as_posix())
            print("  +", path.relative_to(ROOT).as_posix())
        else:
            print("  ! missing", path.relative_to(ROOT).as_posix())
print(f"wrote {OUT}  ({OUT.stat().st_size / 1024:.0f} KB)")
