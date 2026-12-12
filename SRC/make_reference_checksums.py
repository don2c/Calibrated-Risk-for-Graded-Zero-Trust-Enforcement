"""Maintain the checksum manifest for immutable reference inputs."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
import config


ROOT = Path(config.ROOT)
PATTERNS = [
    "data/manifests/**/*.gz",
    "results/predictions/*.json",
    "results/predictions/*.npz",
    "results/runs/*.json",
    "results/runs/*.log",
    "results/runs/*.pt",
]


def main():
    excluded = {ROOT / "results" / "runs" / "stats.json"}
    paths = sorted({
        path
        for pattern in PATTERNS
        for path in ROOT.glob(pattern)
        if path.is_file() and path not in excluded
    })
    lines = []
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.relative_to(ROOT).as_posix()}")
    output = ROOT / "REFERENCE_SHA256SUMS"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(lines)} checksums to {output}")


if __name__ == "__main__":
    main()
