"""Preflight the raw dataset layout before preprocessing starts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
import config


REQUIRED = {
    "UNSW-NB15": [
        Path(config.UNSW_DIR) / "NUSW-NB15_features.csv",
        *[Path(config.UNSW_DIR) / f"UNSW-NB15_{index}.csv" for index in range(1, 5)],
    ],
    "CICDDoS2019-01-12": [
        Path(config.DDOS_FULL_0112) / name
        for name in ["DrDoS_LDAP.csv", "DrDoS_MSSQL.csv", "DrDoS_NetBIOS.csv", "DrDoS_UDP.csv", "Syn.csv", "UDPLag.csv"]
    ],
    "CICDDoS2019-03-11": [
        Path(config.DDOS_FULL_0311) / name
        for name in ["LDAP.csv", "MSSQL.csv", "NetBIOS.csv", "Portmap.csv", "Syn.csv", "UDP.csv", "UDPLag.csv"]
    ],
}


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hash-record", help="optional JSON output containing sizes and SHA-256 hashes")
    args = parser.parse_args()

    missing = []
    empty = []
    record = {}
    for dataset, paths in REQUIRED.items():
        record[dataset] = []
        for path in paths:
            if not path.is_file():
                missing.append(str(path))
                continue
            size = path.stat().st_size
            if size == 0:
                empty.append(str(path))
            item = {"path": str(path), "bytes": size}
            if args.hash_record:
                item["sha256"] = sha256(path)
            record[dataset].append(item)

    if missing or empty:
        if missing:
            print("missing raw files:", file=sys.stderr)
            for path in missing:
                print(f"  {path}", file=sys.stderr)
        if empty:
            print("empty raw files:", file=sys.stderr)
            for path in empty:
                print(f"  {path}", file=sys.stderr)
        raise SystemExit(1)

    if args.hash_record:
        output = Path(args.hash_record)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2)
            stream.write("\n")
        print(f"raw data valid; hash record written to {output}")
    else:
        count = sum(len(paths) for paths in REQUIRED.values())
        print(f"raw data valid: {count} required files present")


if __name__ == "__main__":
    main()
