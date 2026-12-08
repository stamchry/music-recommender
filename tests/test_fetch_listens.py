import json
import pytest
from unittest.mock import patch
from requests.models import Response
from src.fetch_listens import (
    fetch_listens,
    main,
    ListenBrainzFetchError,
    USER_AGENT,
)


def make_response(status=200, body=b"", content_type="application/json", headers=None):
    """Build a real requests.Response so raise_for_status()/json() behave normally."""
    response = Response()
    response.status_code = status
    response._content = body
    if content_type:
        response.headers["Content-Type"] = content_type
    if headers:
        response.headers.update(headers)
    return response


def listens_payload(payload):
    return json.dumps({"payload": {"count": len(payload), "listens": payload}}).encode()


GOOD_BODY = listens_payload([
    {"listened_at": 1620000000, "track_metadata": {"track_name": "Test Track"}}
])


@patch("src.fetch_listens.time.sleep")
@patch("src.fetch_listens.requests.get")
def test_fetch_listens_success(mock_get, mock_sleep):
    mock_get.return_value = make_response(body=GOOD_BODY)

    listens = fetch_listens("test_user", max_pages=1)

    assert len(listens) == 1
    assert listens[0]["track_metadata"]["track_name"] == "Test Track"
    mock_get.assert_called_once()


@patch("src.fetch_listens.time.sleep")
@patch("src.fetch_listens.requests.get")
def test_fetch_listens_sends_descriptive_user_agent(mock_get, mock_sleep):
    mock_get.return_value = make_response(body=GOOD_BODY)

    fetch_listens("test_user", token="abc123", max_pages=1)

    headers = mock_get.call_args.kwargs["headers"]
    assert headers["User-Agent"] == USER_AGENT
    assert headers["Authorization"] == "Token abc123"


@patch("src.fetch_listens.time.sleep")
@patch("src.fetch_listens.requests.get")
def test_fetch_listens_retries_empty_body(mock_get, mock_sleep):
    """A 2xx with an empty body (the CI failure mode) must be retried, not parsed."""
    mock_get.side_effect = [
        make_response(body=b""),
        make_response(body=GOOD_BODY),
    ]

    listens = fetch_listens("test_user", max_pages=1)

    assert len(listens) == 1
    assert mock_get.call_count == 2


@patch("src.fetch_listens.time.sleep")
@patch("src.fetch_listens.requests.get")
def test_fetch_listens_retries_html_block_page(mock_get, mock_sleep):
    mock_get.side_effect = [
        make_response(body=b"<html>blocked by gateway</html>", content_type="text/html"),
        make_response(body=GOOD_BODY),
    ]

    listens = fetch_listens("test_user", max_pages=1)

    assert len(listens) == 1
    assert mock_get.call_count == 2


@patch("src.fetch_listens.time.sleep")
@patch("src.fetch_listens.requests.get")
def test_fetch_listens_raises_when_first_page_never_succeeds(mock_get, mock_sleep):
    mock_get.return_value = make_response(body=b"")

    with pytest.raises(ListenBrainzFetchError):
        fetch_listens("test_user", max_pages=1)

    assert mock_get.call_count == 3


@patch("src.fetch_listens.time.sleep")
@patch("src.fetch_listens.requests.get")
def test_fetch_listens_honours_retry_after_on_429(mock_get, mock_sleep):
    mock_get.side_effect = [
        make_response(status=429, body=b'{"code":429}', headers={"Retry-After": "7"}),
        make_response(body=GOOD_BODY),
    ]

    listens = fetch_listens("test_user", max_pages=1)

    assert len(listens) == 1
    mock_sleep.assert_any_call(7.0)


@patch("src.fetch_listens.time.sleep")
@patch("src.fetch_listens.requests.get")
def test_fetch_listens_returns_partial_history_when_later_page_fails(mock_get, mock_sleep):
    mock_get.side_effect = [
        make_response(body=GOOD_BODY),
        make_response(body=b""),
        make_response(body=b""),
        make_response(body=b""),
    ]

    listens = fetch_listens("test_user", max_pages=2)

    assert len(listens) == 1


@patch("src.fetch_listens.load_dotenv")
@patch("src.fetch_listens.fetch_listens")
def test_main_isolates_failing_users(mock_fetch, mock_dotenv, tmp_path, monkeypatch):
    monkeypatch.setenv("LISTENBRAINZ_USERNAMES", "good_user,bad_user")
    monkeypatch.delenv("LISTENBRAINZ_TOKEN", raising=False)
    monkeypatch.delenv("AWS_S3_BUCKET", raising=False)
    monkeypatch.setattr("src.config.DATA_RAW", tmp_path)

    def fake_fetch(username, token=None, max_pages=5):
        if username == "bad_user":
            raise ListenBrainzFetchError("blocked")
        return [{"listened_at": 1}]

    mock_fetch.side_effect = fake_fetch

    main()

    assert (tmp_path / "good_user_listens.json").exists()
    assert not (tmp_path / "bad_user_listens.json").exists()


@patch("src.fetch_listens.load_dotenv")
@patch("src.fetch_listens.fetch_listens")
def test_main_raises_when_every_user_fails(mock_fetch, mock_dotenv, tmp_path, monkeypatch):
    monkeypatch.setenv("LISTENBRAINZ_USERNAMES", "user_a,user_b")
    monkeypatch.delenv("LISTENBRAINZ_TOKEN", raising=False)
    monkeypatch.delenv("AWS_S3_BUCKET", raising=False)
    monkeypatch.setattr("src.config.DATA_RAW", tmp_path)
    mock_fetch.side_effect = ListenBrainzFetchError("blocked")

    with pytest.raises(ListenBrainzFetchError):
        main()
