import json

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sparse

from src.evaluate import _apply_matrix_transform, precision_recall_ndcg_map, verify_manifest
from src.run_manifest import sha256_file


def test_ranking_metrics_perfect_order():
    metrics = precision_recall_ndcg_map([1, 1, 0, 0], n_relevant=2, k=4)
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 1.0
    assert metrics["ndcg"] == 1.0
    assert metrics["map"] == 1.0


def test_ranking_metrics_empty_relevant():
    metrics = precision_recall_ndcg_map([0, 0], n_relevant=0, k=2)
    assert metrics == {"precision": 0.0, "recall": 0.0, "ndcg": 0.0, "map": 0.0}


def test_verify_manifest_accepts_matching_hash(tmp_path):
    parquet = tmp_path / "listens.parquet"
    pd.DataFrame({"user_name": ["u1"], "artist_name": ["A"]}).to_parquet(parquet)
    manifest = tmp_path / "run_manifest.json"
    manifest.write_text(json.dumps({"parquet": {"sha256": sha256_file(parquet)}}))

    status = verify_manifest(parquet, manifest, None, require_match=True)
    assert status["status"] == "match"


def test_verify_manifest_rejects_stale_parquet(tmp_path):
    parquet = tmp_path / "listens.parquet"
    pd.DataFrame({"user_name": ["u1"], "artist_name": ["A"]}).to_parquet(parquet)
    manifest = tmp_path / "run_manifest.json"
    manifest.write_text(json.dumps({"parquet": {"sha256": "not-the-hash"}}))

    with pytest.raises(ValueError, match="does not match"):
        verify_manifest(parquet, manifest, None, require_match=True)


def test_verify_manifest_rejects_model_dataset_mismatch(tmp_path):
    parquet = tmp_path / "listens.parquet"
    pd.DataFrame({"user_name": ["u1"], "artist_name": ["A"]}).to_parquet(parquet)
    manifest = tmp_path / "run_manifest.json"
    manifest.write_text(json.dumps({
        "parquet": {
            "sha256": sha256_file(parquet),
            "users": 2,
            "artists": 1,
        }
    }))
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    import pickle
    with open(model_dir / "mappings.pkl", "wb") as f:
        pickle.dump({"user_cat": ["u1"], "artist_cat": ["A"]}, f)

    with pytest.raises(ValueError, match="Model mappings do not match"):
        verify_manifest(parquet, manifest, model_dir, require_match=True)


def test_apply_matrix_transform_only_changes_nonzeros():
    matrix = sparse.csr_matrix(np.array([[1.0, 100.0], [0.0, 4.0]]))
    capped = _apply_matrix_transform(matrix, "cap20")
    assert capped[0, 0] == 1.0
    assert capped[0, 1] == 20.0
    assert capped[1, 0] == 0.0
    assert capped[1, 1] == 4.0
