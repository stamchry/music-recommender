import json
import pytest
import requests
import numpy as np
import pandas as pd
from unittest.mock import MagicMock, patch
from src import lambda_function

@pytest.fixture
def mock_cached_model():
    lambda_function.MODEL_CACHE.clear()
    mock_model = MagicMock()
    mock_model.item_factors = np.array([
        [1.0, 0.0], [0.5, 0.5], [0.1, 0.1]
    ])
    mock_model.recommend.return_value = ([0, 1], [0.95, 0.75])
    mappings = {
        "user_cat": pd.Index(["test_user"]),
        "artist_cat": pd.Index(["Daft Punk", "Kraftwerk", "Black Sabbath"])
    }
    lambda_function.MODEL_CACHE["model"] = mock_model
    lambda_function.MODEL_CACHE["mappings"] = mappings
    return mock_model, mappings

def test_autocomplete_endpoint(mock_cached_model):
    event = {"queryStringParameters": {"autocomplete": "daft"}}
    response = lambda_function.lambda_handler(event)
    assert response["statusCode"] == 200
    data = json.loads(response["body"])
    assert data["matches"] == ["Daft Punk"]

def test_predict_custom_mixer_negative_rating(mock_cached_model):
    event = {
        "queryStringParameters": {
            "artists": "Daft Punk:5,Black Sabbath:-5"
        }
    }
    response = lambda_function.lambda_handler(event)
    assert response["statusCode"] == 200
    data = json.loads(response["body"])
    assert data["profile_matches_found"] == 2
    assert "recommendations" in data
    assert len(data["recommendations"]) > 0

def test_recommendations_include_entity_metadata(mock_cached_model):
    model, mappings = mock_cached_model
    lambda_function.MODEL_CACHE["artist_metadata"] = {
        "Daft Punk": {
            "mbid": "00000000-0000-0000-0000-000000000001",
            "type": "Group",
            "disambiguation": "French electronic duo",
            "tags": ["electronic"],
            "content_type": "music",
            "ambiguous": False,
        }
    }
    lambda_function.MODEL_CACHE["item_norms"] = np.array([1.0, 0.7, 0.14])
    lambda_function.MODEL_CACHE["item_norm_percentiles"] = np.array([99.9, 50.0, 10.0])
    lambda_function.MODEL_CACHE["score_norm_exponent"] = 0.5

    response = lambda_function.lambda_handler({
        "queryStringParameters": {"artists": "Daft Punk:5"}
    })
    data = json.loads(response["body"])
    first = data["recommendations"][0]
    assert first["metadata"]["content_type"] == "music"
    assert first["metadata"]["musicbrainz_url"].endswith(first["metadata"]["mbid"])
    assert first["item_norm_percentile"] == 99.9
    assert data["scoring"]["norm_exponent"] == 0.5


def test_lambda_handler_post_json_body(mock_cached_model):
    event = {
        "body": json.dumps({
            "artists": [{"name": "Daft Punk", "rating": 5.0}]
        })
    }
    response = lambda_function.lambda_handler(event)
    assert response["statusCode"] == 200
    data = json.loads(response["body"])
    assert data["username"] == "Studio Custom Profile"

@patch("src.lambda_function.requests.get")
def test_fetch_user_artist_profile_404(mock_get, mock_cached_model):
    mock_get.return_value = MagicMock(status_code=404)
    res = lambda_function.lambda_handler({"queryStringParameters": {"username": "unknown_user"}})
    assert res["statusCode"] == 404
    assert "No listening history found" in json.loads(res["body"])["error"]

@patch("src.lambda_function.requests.get")
def test_fetch_user_artist_profile_success(mock_get, mock_cached_model):
    mock_resp = MagicMock(status_code=200)
    mock_resp.text = '{"payload": {"artists": [{"artist_name": "Daft Punk", "listen_count": 42}]}}'
    mock_resp.json.return_value = {
        "payload": {
            "artists": [
                {"artist_name": "Daft Punk", "listen_count": 42}
            ]
        }
    }
    mock_get.return_value = mock_resp
    res = lambda_function.lambda_handler({"queryStringParameters": {"username": "test_user"}})
    assert res["statusCode"] == 200
    data = json.loads(res["body"])
    assert data["username"] == "test_user"
    assert data["profile_matches_found"] == 1

@patch("src.lambda_function.requests.get")
def test_fetch_user_artist_profile_204_fallback(mock_get, mock_cached_model):
    resp_stats_204 = MagicMock(status_code=204, text="")
    resp_listens_200 = MagicMock(status_code=200, text='{"payload": {"listens": [...]}}')
    resp_listens_200.json.return_value = {
        "payload": {
            "listens": [
                {"track_metadata": {"artist_name": "Daft Punk"}},
                {"track_metadata": {"artist_name": "Daft Punk"}},
                {"track_metadata": {"artist_name": "Kraftwerk"}}
            ]
        }
    }
    mock_get.side_effect = [resp_stats_204, resp_listens_200]
    res = lambda_function.lambda_handler({"queryStringParameters": {"username": "mock_fallback_user"}})
    assert res["statusCode"] == 200
    data = json.loads(res["body"])
    assert data["username"] == "mock_fallback_user"
    assert data["profile_matches_found"] == 2


def test_listenbrainz_get_retries_transient_connection_error():
    success = MagicMock(status_code=200, text='{"payload": {"artists": []}}')
    with patch(
        "src.lambda_function.requests.get",
        side_effect=[requests.exceptions.ConnectionError("reset"), success],
    ) as mock_get, patch("src.lambda_function.time.sleep"):
        result = lambda_function.listenbrainz_get(
            "https://api.listenbrainz.org/1/stats/user/test/artists"
        )
    assert result is success
    assert mock_get.call_count == 2


def test_listenbrainz_get_solves_browser_challenge():
    challenge = MagicMock(
        status_code=200,
        text='<title>Verifying your browser</title> <script>const c="abc",t="123",d=1</script> __meb_verify',
        url="https://api.listenbrainz.org/1/stats/user/test/artists?count=5",
    )
    success = MagicMock(
        status_code=200,
        text='{"payload": {"artists": []}}',
    )
    success.json.return_value = {"payload": {"artists": []}}

    with patch("src.lambda_function.requests.get", return_value=challenge), \
         patch("src.lambda_function.LISTENBRAINZ_SESSION.post") as mock_post, \
         patch("src.lambda_function.LISTENBRAINZ_SESSION.get", return_value=success):
        mock_post.return_value = MagicMock(status_code=302)
        result = lambda_function.listenbrainz_get(
            "https://api.listenbrainz.org/1/stats/user/test/artists",
            params={"count": 5},
        )

    assert result is success
    mock_post.assert_called_once()
    args, kwargs = mock_post.call_args
    assert args[0] == "https://listenbrainz.org/__meb_verify"
    assert kwargs["data"]["c"] == "abc"
    assert kwargs["data"]["d"] == "1"
    assert kwargs["headers"]["Origin"] == "https://api.listenbrainz.org"


@patch("src.lambda_function.requests.get")
def test_lambda_handler_returns_503_when_challenge_cannot_be_solved(mock_get, mock_cached_model):
    challenge = MagicMock(
        status_code=200,
        text='<title>Verifying your browser</title> <script>const c="abc",t="123",d=1</script> __meb_verify',
        url="https://api.listenbrainz.org/1/stats/user/test_user/artists?count=50",
    )
    mock_get.return_value = challenge
    with patch("src.lambda_function.solve_listenbrainz_challenge", return_value=False):
        res = lambda_function.lambda_handler({"queryStringParameters": {"username": "test_user"}})
    assert res["statusCode"] == 503
    assert "browser verification" in json.loads(res["body"])["error"].lower()

