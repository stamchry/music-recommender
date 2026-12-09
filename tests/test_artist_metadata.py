import pandas as pd

from src.artist_metadata import build_artist_metadata, classify_content_type, load_artist_metadata


def test_classify_audio_drama_before_music_type():
    assert classify_content_type("Other", ["audio drama", "hörspiel"]) == "audio_drama"
    assert classify_content_type("Group", ["rock"]) == "music"
    assert classify_content_type("Person", ["audiobook"]) == "audiobook"
    assert classify_content_type("Other", []) == "unknown"


def test_build_metadata_resolves_primary_mbid_without_network(tmp_path):
    parquet = tmp_path / "listens.parquet"
    pd.DataFrame({
        "user_name": ["u1", "u2", "u3"],
        "artist_name": ["Ambiguous", "Ambiguous", "Ambiguous"],
        "artist_mbid": ["mbid-a", "mbid-a", "mbid-b"],
    }).to_parquet(parquet)

    output = tmp_path / "artist_metadata.pkl"
    metadata = build_artist_metadata(
        parquet_path=parquet,
        model_dir=None,
        output_path=output,
        limit=10,
        enrich=False,
    )

    assert metadata["Ambiguous"]["mbid"] == "mbid-a"
    assert metadata["Ambiguous"]["ambiguous"] is True
    assert metadata["Ambiguous"]["mbid_variants"] == 2
    assert load_artist_metadata(output)["Ambiguous"]["mbid"] == "mbid-a"


class FakeResponse:
    status_code = 200

    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, payload):
        self.payload = payload
        self.calls = 0

    def get(self, *args, **kwargs):
        self.calls += 1
        return FakeResponse(self.payload)


def test_build_metadata_enriches_known_mbid(tmp_path):
    parquet = tmp_path / "listens.parquet"
    pd.DataFrame({
        "user_name": ["u1"],
        "artist_name": ["Die drei ???"],
        "artist_mbid": ["e028fab5-39ae-4ed9-b8c2-c4344d88b171"],
    }).to_parquet(parquet)
    output = tmp_path / "artist_metadata.pkl"

    session = FakeSession({
        "id": "e028fab5-39ae-4ed9-b8c2-c4344d88b171",
        "name": "Die drei ???",
        "type": "Other",
        "disambiguation": "fictitious artist",
        "tags": [{"name": "audio drama"}, {"name": "hörspiel"}],
    })
    metadata = build_artist_metadata(
        parquet_path=parquet,
        model_dir=None,
        output_path=output,
        limit=5,
        enrich=True,
        session=session,
        sleep_seconds=0,
    )

    entry = metadata["Die drei ???"]
    assert entry["content_type"] == "audio_drama"
    assert entry["mbid"] == "e028fab5-39ae-4ed9-b8c2-c4344d88b171"
    assert session.calls == 1


def test_load_missing_metadata_returns_empty(tmp_path):
    assert load_artist_metadata(tmp_path / "missing.pkl") == {}


def test_load_metadata_drops_wrong_name_search_guess(tmp_path):
    import pickle

    path = tmp_path / "artist_metadata.pkl"
    with open(path, "wb") as f:
        pickle.dump({
            "TKKG": {
                "name": "Peter & Die TKKG-Bande",
                "source": "search",
                "content_type": "unknown",
            },
            "Die drei ???": {
                "name": "Die drei ???",
                "source": "search",
                "content_type": "audio_drama",
            },
            "Artist Alias": {
                "name": "Canonical Name",
                "source": "mbid",
                "content_type": "music",
            },
        }, f)

    loaded = load_artist_metadata(path)
    assert "TKKG" not in loaded
    assert loaded["Die drei ???"]["content_type"] == "audio_drama"
    assert loaded["Artist Alias"]["content_type"] == "music"
