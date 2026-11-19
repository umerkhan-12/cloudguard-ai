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
    print("restart the app: streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
