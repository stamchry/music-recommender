import json

import pandas as pd

from src.run_manifest import MANIFEST_FILENAME, build_run_manifest, sha256_file


def test_build_run_manifest_records_dataset_and_artifacts(tmp_path):
    parquet = tmp_path / "listens.parquet"
    pd.DataFrame({
        "user_name": ["u1", "u1", "u2"],
        "artist_name": ["Artist A", "Artist B", "Artist A"],
    }).to_parquet(parquet)

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "als_model.pkl").write_bytes(b"model")
    (model_dir / "mappings.pkl").write_bytes(b"mappings")

    manifest = build_run_manifest(
        parquet,
        model_dir,
        config={"score_norm_exponent": 0.5},
    )

    assert (model_dir / MANIFEST_FILENAME).exists()
    assert manifest["parquet"]["rows"] == 3
    assert manifest["parquet"]["users"] == 2
    assert manifest["parquet"]["artists"] == 2
    assert manifest["config"]["score_norm_exponent"] == 0.5
    assert "als_model.pkl" in manifest["artifacts"]

    on_disk = json.loads((model_dir / MANIFEST_FILENAME).read_text())
    assert on_disk["parquet"]["sha256"] == sha256_file(parquet)
