"""Download the public datasets.

    python -m cloudguard.download                 # IAM + Terraform gold/eval
    python -m cloudguard.download --tf-train      # also the 100 MB Terraform train set
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

from . import config as C

_UA = {"User-Agent": "Mozilla/5.0 (cloudguard-ai dataset fetch)"}


def _fetch(url: str, dest: Path, min_bytes: int = 500) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"  ok (cached)  {dest.name}  {dest.stat().st_size / 1e6:.1f} MB")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
        shutil.copyfileobj(r, fh, length=1 << 20)
    if tmp.stat().st_size < min_bytes:
        tmp.unlink()
        raise RuntimeError(f"download of {url} returned almost no data")
    tmp.replace(dest)
    print(f"  downloaded   {dest.name}  {dest.stat().st_size / 1e6:.1f} MB")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_iam() -> None:
    print("IAM dataset (Mendeley Data, DOI 10.17632/3pddspdv4v.1)")
    for dest, url in C.IAM_URLS.items():
        _fetch(url, dest)
        if _sha256(dest) != C.IAM_SHA256[dest]:
            raise RuntimeError(f"checksum mismatch for {dest.name}: the published file changed")


def download_terraform(train: bool = False, eval_: bool = True, gold: bool = True) -> None:
    print("Terraform dataset (ManassehV2/IaC_Violation_Detection)")
    wanted = []
    if gold:
        wanted.append(C.TF_GOLD)
    if eval_:
        wanted.append(C.TF_EVAL)
    if train:
        wanted.append(C.TF_TRAIN)
    for dest in wanted:
        packed = dest.with_suffix(".zip")   # the repository ships aws_train.csv zipped (GitHub size limit)
        if not dest.exists() and packed.exists():
            import zipfile
            with zipfile.ZipFile(packed) as z:
                z.extract(dest.name, dest.parent)
            print(f"  unzipped     {dest.name} from {packed.name}")
        _fetch(C.TF_URLS[dest], dest, min_bytes=10_000)   # LFS pointers are ~130 bytes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tf-train", action="store_true", help="also fetch the 100 MB train split")
    ap.add_argument("--skip-iam", action="store_true")
    ap.add_argument("--skip-tf", action="store_true")
    a = ap.parse_args()
    if not a.skip_iam:
        download_iam()
    if not a.skip_tf:
        download_terraform(train=a.tf_train)


if __name__ == "__main__":
    main()
