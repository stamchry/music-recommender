import pytest
import pandas as pd
from src.train_model import train_model, load_user_artist_counts, transform_play_counts

def test_load_user_artist_counts_ignores_wide_columns(tmp_path):
    df = pd.DataFrame({
        "user_name": ["user1", "user1", "user2"],
        "artist_name": ["Artist A", "Artist A", "Artist B"],
        "track_name": ["Track 1", "Track 2", "Track 3"],
        "recording_mbid": ["mbid-1", "mbid-2", "mbid-3"],
    })
    input_file = tmp_path / "listens.parquet"
    df.to_parquet(input_file)

    counts = load_user_artist_counts(input_file)

    assert list(counts.columns) == ["user_name", "artist_name", "plays"]
    row = counts[(counts["user_name"] == "user1") & (counts["artist_name"] == "Artist A")]
    assert int(row.iloc[0]["plays"]) == 2

def test_train_model_success(tmp_path):
    df = pd.DataFrame({
        "user_name": ["user1", "user1", "user2", "user2", "user3"],
        "artist_name": ["Artist A", "Artist B", "Artist A", "Artist C", "Artist B"]
    })
    input_file = tmp_path / "all_listens.parquet"
    model_dir = tmp_path / "models"
    df.to_parquet(input_file)
    
    train_model(input_file, model_dir, factors=5, iterations=2)
    
    assert (model_dir / "als_model.pkl").exists()
    assert (model_dir / "mappings.pkl").exists()

def test_transform_play_counts_variants():
    df = pd.DataFrame({"plays": [1.0, 20.0, 100.0]})

    assert transform_play_counts(df, "raw")["plays"].tolist() == [1.0, 20.0, 100.0]
    assert transform_play_counts(df, "cap20")["plays"].tolist() == [1.0, 20.0, 20.0]
    assert transform_play_counts(df, "sqrt")["plays"].tolist() == [1.0, pytest.approx(20 ** 0.5), 10.0]
    assert transform_play_counts(df, "log1p")["plays"].iloc[-1] == pytest.approx(__import__("numpy").log1p(100))

    with pytest.raises(ValueError, match="Unknown ALS_COUNT_TRANSFORM"):
        transform_play_counts(df, "bogus")


def test_train_model_accepts_count_transform(tmp_path):
    df = pd.DataFrame({
        "user_name": ["user1", "user1", "user2", "user2"],
        "artist_name": ["Artist A", "Artist B", "Artist A", "Artist C"],
    })
    input_file = tmp_path / "all_listens.parquet"
    df.to_parquet(input_file)

    train_model(input_file, tmp_path / "models", factors=5, iterations=2, count_transform="cap20")
    assert (tmp_path / "models" / "als_model.pkl").exists()


def test_train_model_empty_data(tmp_path, caplog):
    df = pd.DataFrame(columns=["user_name", "artist_name"])
    input_file = tmp_path / "empty.parquet"
    model_dir = tmp_path / "models"
    df.to_parquet(input_file)
    
    train_model(input_file, model_dir)
    assert "No data available" in caplog.text
    assert not (model_dir / "als_model.pkl").exists()
