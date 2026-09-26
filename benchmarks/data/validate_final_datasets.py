#!/usr/bin/env python
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()

    manifest_path = args.manifest.resolve()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    workspace_root = manifest_path.parents[2]
    failures: list[str] = []
    for name, metadata in sorted(data["artifacts"].items()):
        artifact = Path(metadata["path"])
        if not artifact.is_absolute():
            artifact = workspace_root / artifact
        if not artifact.is_file():
            failures.append(f"{name}: missing {artifact}")
            continue
        actual_sha = sha256(artifact)
        if actual_sha != metadata["sha256"]:
            failures.append(
                f"{name}: sha256 {actual_sha} != {metadata['sha256']}"
            )
        table = pq.read_table(artifact, columns=["id"])
        ids = table.column("id").to_pylist()
        if len(ids) != int(metadata["rows"]):
            failures.append(
                f"{name}: rows {len(ids)} != {metadata['rows']}"
            )
        if ids != metadata["ids"]:
            failures.append(f"{name}: frozen ID order does not match manifest")
    if failures:
        raise SystemExit("\n".join(failures))

    print(
        json.dumps(
            {
                "artifacts": len(data["artifacts"]),
                "rows": {
                    name: metadata["rows"]
                    for name, metadata in sorted(data["artifacts"].items())
                },
                "amc_scope": data.get("amc_scope"),
                "status": "valid",
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
