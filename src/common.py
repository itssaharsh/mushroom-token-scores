"""Run infrastructure shared by every script.

Conventions enforced here (CLAUDE.md / 03-PROTOCOL.md §9):
- every run writes to a fresh ``results/<run_id>/`` directory, never overwriting
- every run writes ``manifest.json`` with git SHA, seed, args, input hashes,
  package versions, and start/end timestamps
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
CACHE_DIR = PROJECT_ROOT / "cache"

_MANIFEST_PACKAGES = ("numpy", "scipy", "pandas", "pyarrow")


def git_sha() -> str:
    out = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


def git_dirty() -> bool:
    out = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return bool(out.stdout.strip())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def new_run_dir(run_name: str) -> Path:
    """Create a fresh results directory. Existing dirs are never reused:
    a re-run of ``foo`` becomes ``foo_r2``, ``foo_r3``, ...
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    candidate = RESULTS_DIR / run_name
    n = 1
    while candidate.exists():
        n += 1
        candidate = RESULTS_DIR / f"{run_name}_r{n}"
    candidate.mkdir(parents=True)
    return candidate


class RunContext:
    """Owns one results/<run_id>/ directory and its manifest."""

    def __init__(self, run_name: str, args: dict[str, Any], seed: int) -> None:
        self.run_dir = new_run_dir(run_name)
        self.run_id = self.run_dir.name
        self._manifest: dict[str, Any] = {
            "run_id": self.run_id,
            "git_sha": git_sha(),
            "git_dirty": git_dirty(),
            "seed": seed,
            "args": args,
            "argv": sys.argv,
            "python": sys.version,
            "packages": {p: metadata.version(p) for p in _MANIFEST_PACKAGES},
            "input_hashes": {},
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "finished_utc": None,
        }
        self._log_path = self.run_dir / "log.txt"
        self._write()

    def add_input(self, path: Path) -> None:
        self._manifest["input_hashes"][str(path)] = sha256_file(path)
        self._write()

    def log(self, msg: str) -> None:
        line = f"[{datetime.now(timezone.utc).isoformat()}] {msg}"
        print(line)
        with open(self._log_path, "a") as f:
            f.write(line + "\n")

    def finish(self) -> None:
        self._manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        self._write()

    def _write(self) -> None:
        with open(self.run_dir / "manifest.json", "w") as f:
            json.dump(self._manifest, f, indent=2)
