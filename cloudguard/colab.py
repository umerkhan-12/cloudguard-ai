"""Helpers for the Colab notebook: run a step, stop at the real failure, survive disconnects."""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path


def link_drive(folder: str = "cloudguard_ai_runs", root: str = "/content/cloudguard_ai") -> None:
    """Keep results/ and artifacts/ on Google Drive so a disconnected session loses nothing."""
    from google.colab import drive
    drive.mount("/content/drive")
    base = Path("/content/drive/MyDrive") / folder
    for name in ("results", "artifacts"):
        target = base / name
        target.mkdir(parents=True, exist_ok=True)
        link = Path(root) / name
        if link.is_symlink() or link.exists():
            if link.is_symlink():
                link.unlink()
            else:                                   # a real folder: move what is in it, then link
                for f in link.iterdir():
                    f.rename(target / f.name)
                link.rmdir()
        link.symlink_to(target, target_is_directory=True)
    print("results/ and artifacts/ now live in Google Drive:", base)


FORCE: list[str] = []      # names (or parts of names) of steps to redo even if their output exists


def step(name: str, cmd: str, outputs: list[str], force: bool = False) -> None:
    """Run a shell command; skip it if its outputs exist; raise (stop Run all) if it fails."""
    force = force or any(f.lower() in name.lower() for f in FORCE)
    if not force and outputs and all(os.path.exists(o) for o in outputs):
        print(f"[skip] {name}: already done ({', '.join(outputs)})")
        return
    print(f"[run ] {name}\n       $ {cmd}", flush=True)
    t0 = time.time()
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end="")
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"Step '{name}' failed (exit code {code}). Scroll up to the red "
                           "traceback above, take a screenshot of it and send it.")
    missing = [o for o in outputs if not os.path.exists(o)]
    if missing:
        raise RuntimeError(f"Step '{name}' ended without producing {missing}. "
                           "Scroll up and read the last lines of its output.")
    print(f"[done] {name} in {(time.time() - t0) / 60:.1f} min")
