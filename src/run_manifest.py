"""Write a reproducible run manifest next to the model artifacts.

The manifest ties the model to the exact parquet and configuration that
produced it.  That is what makes an evaluation report meaningful: the S3
parquet and the live model must describe the same run.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import duckdb

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "run_manifest.json"


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_sha(project_root: str | Path | None = None) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(project_root) if project_root else None,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return result.stdout.strip() or None
    except Exception:
        return None


def dataset_counts(parquet_path: str | Path) -> dict:
    con = duckdb.connect()
    try:
        rows, users, artists = con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT user_name), COUNT(DISTINCT artist_name) "
            "FROM read_parquet(?)",
            [str(parquet_path)],
        ).fetchone()
        return {
            "rows": int(rows),
            "users": int(users),
            "artists": int(artists),
        }
    finally:
        con.close()


def build_run_manifest(
    parquet_path: str | Path,
    model_dir: str | Path,
    config: dict | None = None,
    extra: dict | None = None,
) -> dict:
    parquet_path = Path(parquet_path)
    model_dir = Path(model_dir)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha(),
        "parquet": {
            "path": str(parquet_path),
            "size_bytes": parquet_path.stat().st_size,
            "sha256": sha256_file(parquet_path),
            **dataset_counts(parquet_path),
        },
        "config": config or {},
        "artifacts": {},
    }

    for name in ("als_model.pkl", "mappings.pkl", "artist_metadata.pkl"):
        path = model_dir / name
        if path.exists():
            manifest["artifacts"][name] = {
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }

    if extra:
        manifest.update(extra)

    model_dir.mkdir(parents=True, exist_ok=True)
    output_path = model_dir / MANIFEST_FILENAME
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    logger.info("Wrote run manifest to %s", output_path)
    return manifest
