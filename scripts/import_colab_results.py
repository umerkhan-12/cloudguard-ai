"""Unpack a zip downloaded from the Colab notebook into this project.

    python scripts/import_colab_results.py C:\\Users\\you\\Downloads\\cloudguard_results.zip

Only files under results/, artifacts/ and data/processed/ are extracted, and
paths that would land outside the project are refused.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALLOWED = ("results/", "artifacts/", "data/processed/")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    if not src.exists():
        sys.exit(f"not found: {src}")
    n = 0
    with zipfile.ZipFile(src) as z:
        for info in z.infolist():
            name = info.filename.replace("\\", "/")
            target = (ROOT / name).resolve()
            if info.is_dir() or not name.startswith(ALLOWED) or ROOT not in target.parents:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(info))
            n += 1
    print(f"extracted {n} files into {ROOT}")
    stats = ROOT / "results" / "iamreal_dataset_stats.json"
    splits = ROOT / "data" / "processed" / "real_iam_splits.json"
    if stats.exists() and splits.exists():
        import hashlib
        import json
        local = hashlib.sha1(splits.read_bytes()).hexdigest()[:12]
        remote = json.loads(stats.read_text()).get("splits_sha1")
        if remote == local:
            print(f"real-IAM split fingerprint matches ({local}): the Real IAM page lines up with Colab")
        else:
            print(f"WARNING: real-IAM split fingerprint differs (Colab {remote}, this PC {local}). "
                  "Re-run `python -m cloudguard.real_iam` and `python -m cloudguard.train_real` here, "
                  "and treat per-policy predictions from Colab as unmatched.")
    print("restart the app: streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
