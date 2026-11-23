"""Verify the released dataset without running inference or changing its files."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "data/benchmark/protocol_state_tracking_v1",
    )
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    for record in manifest["files"]:
        path = (dataset / record["path"]).resolve()
        if not path.is_relative_to(dataset):
            raise ValueError(f"Manifest path outside dataset: {record['path']}")
        raw = path.read_bytes()
        if len(raw) != record["bytes"]:
            raise ValueError(f"File size mismatch: {record['path']}")
        if hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {record['path']}")

    expected = {"train": 1626, "dev": 360, "test_id": 360,
                "test_family_ood": 1200, "test_length_ood": 220}
    if manifest["splits"] != expected:
        raise ValueError("Unexpected split metadata")
    rows_checked = 0
    for kind in ("chat", "supervision"):
        for condition in manifest["supervisions"]:
            ids = {}
            for split, count in expected.items():
                path = dataset / kind / condition / f"{split}.jsonl"
                rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                        if line.strip()]
                if len(rows) != count:
                    raise ValueError(f"Unexpected row count: {path}")
                rows_checked += len(rows)
                keys = [r["trace_id"] for r in rows]
                if len(keys) != len(set(keys)):
                    raise ValueError(f"Duplicate trace identifier within split: {path}")
                ids[split] = set(keys)
            if not ids["test_length_ood"] <= ids["test_family_ood"]:
                raise ValueError(f"Length membership mismatch: {kind}/{condition}")

    print(json.dumps({"status": "PASS", "manifest_files": len(manifest["files"]),
                      "representation_rows_checked": rows_checked, "splits": expected,
                      "length_is_nested": True}, indent=2))


if __name__ == "__main__":
    main()
