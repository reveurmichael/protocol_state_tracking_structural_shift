"""Check the published scientific files listed in release_manifest.json.

Uses only the Python standard library. No model execution or network requests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=root / "release_manifest.json")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    seen = set()
    total = 0
    for item in manifest["files"]:
        relative = item["path"]
        if relative in seen:
            raise ValueError(f"Duplicate manifest entry: {relative}")
        seen.add(relative)
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or invalid release path: {relative}")
        raw = path.read_bytes()
        if len(raw) != item["bytes"]:
            raise ValueError(f"Size mismatch: {relative}")
        if hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {relative}")
        total += len(raw)
    if "appendix.pdf" not in seen or "supplement/appendix.tex" not in seen:
        raise ValueError("The appendix PDF and source must be covered")
    print(json.dumps({"status": "PASS", "manuscript_version": manifest["manuscript_version"],
                      "files_checked": len(seen), "bytes_checked": total,
                      "scope": "File integrity only; use the experiment verifiers to rescore outputs."},
                     indent=2))


if __name__ == "__main__":
    main()
