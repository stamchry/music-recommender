import os
import json
import time
import logging
import requests
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ListenBrainz requires a descriptive User-Agent with a contact point.
# Requests using requests' default ("python-requests/x.y") can be blocked by
# MetaBrainz's anti-bot gateway, which answers with an empty or HTML body.
# https://listenbrainz.readthedocs.io/en/latest/users/api/#user-agent
USER_AGENT = "MusicRecommender/0.1 ( https://github.com/stamchry/music-recommender )"
MAX_ATTEMPTS = 3
REQUEST_TIMEOUT = 15
# Upper bound for waiting between rate-limited/transient retries (seconds).
MAX_RETRY_WAIT = 60


class ListenBrainzFetchError(RuntimeError):
    """Raised when ListenBrainz returns no usable data after all retries."""


def _retry_delay(response, attempt):
    """Seconds to wait before retrying, preferring the server's own guidance."""
    for header in ("Retry-After", "X-RateLimit-Reset-In"):
        value = response.headers.get(header)
        if value is not None:
            try:
                return min(float(value), MAX_RETRY_WAIT)
            except (TypeError, ValueError):
                pass
    return min(2 ** attempt, MAX_RETRY_WAIT)


def _get_json(url, params, headers, attempts=MAX_ATTEMPTS):
    """
    GET `url` and decode the JSON body, retrying transient, empty and non-JSON
    responses.

    Returns the decoded body, or None if every attempt failed. Empty/non-JSON
    bodies are logged with their status, content-type and a snippet so gateway
    blocks (which answer with a 2xx and an empty or HTML page) are diagnosable
    from CI logs instead of surfacing as a bare JSONDecodeError.
    """
    for attempt in range(attempts):
        try:
            response = requests.get(url, headers=headers, params=params, timeout=REQUEST_TIMEOUT)
        except requests.exceptions.RequestException as e:
            logger.warning(f"Attempt {attempt + 1}/{attempts} failed: {e}. Retrying...")
            time.sleep(min(2 ** attempt, MAX_RETRY_WAIT))
            continue

        if response.status_code == 429:
            wait = _retry_delay(response, attempt)
            logger.warning(f"Rate limited by ListenBrainz (429). Waiting {wait:.1f}s before retrying...")
            time.sleep(wait)
            continue

        try:
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            logger.warning(f"Attempt {attempt + 1}/{attempts} failed: {e}. Retrying...")
            time.sleep(min(2 ** attempt, MAX_RETRY_WAIT))
            continue

        body = response.text or ""
        if not body.strip():
            logger.warning(
                f"Attempt {attempt + 1}/{attempts} got an empty body "
                f"(HTTP {response.status_code}, content-type={response.headers.get('content-type')}). Retrying..."
            )
            time.sleep(min(2 ** attempt, MAX_RETRY_WAIT))
            continue

        try:
            return response.json()
        except ValueError:
            logger.warning(
                f"Attempt {attempt + 1}/{attempts} got a non-JSON body "
                f"(HTTP {response.status_code}, content-type={response.headers.get('content-type')}): "
                f"{body[:200]!r}. Retrying..."
            )
            time.sleep(min(2 ** attempt, MAX_RETRY_WAIT))

    return None


def fetch_listens(username, token=None, max_pages=5):
    """
    Fetch listen history for a ListenBrainz user.

    Raises ListenBrainzFetchError when the first page cannot be fetched, so
    callers can distinguish "this user has no listens" from "ListenBrainz is
    refusing to answer us". If a later page fails, the partial history collected
    so far is returned.
    """
    base_url = f"https://api.listenbrainz.org/1/user/{username}/listens"
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Token {token}"

    all_listens = []
    max_ts = None

    for page in range(max_pages):
        params = {"count": 100}
        if max_ts:
            params["max_ts"] = max_ts

        logger.info(f"Fetching page {page + 1} for {username}...")
        data = _get_json(base_url, params, headers)

        if data is None:
            if page == 0:
                raise ListenBrainzFetchError(
                    f"Could not fetch listens for {username}: ListenBrainz returned no usable response."
                )
            logger.error(
                f"Could not fetch page {page + 1} for {username}; "
                f"keeping the {len(all_listens)} listens collected so far."
            )
            break

        payload = data.get("payload") or {}
        listens = payload.get("listens") or []

        if not listens:
            logger.info("No more listens found.")
            break

        all_listens.extend(listens)
        max_ts = listens[-1].get("listened_at")

        # Respect rate limits (1 request per second is safe)
        time.sleep(1)

    return all_listens


def main():
    load_dotenv(override=True)
    # Support multiple users via comma-separated string, fallback to single username
    usernames_env = os.getenv("LISTENBRAINZ_USERNAMES", os.getenv("LISTENBRAINZ_USERNAME"))
    token = os.getenv("LISTENBRAINZ_TOKEN")

    if not usernames_env:
        logger.error("LISTENBRAINZ_USERNAMES not found in environment.")
        return

    usernames = [u.strip() for u in usernames_env.split(",") if u.strip()]

    from src.config import DATA_RAW
    output_dir = DATA_RAW
    output_dir.mkdir(parents=True, exist_ok=True)

    failures = []
    for username in usernames:
        logger.info(f"Starting fetch for user: {username}")
        try:
            listens = fetch_listens(username, token, max_pages=20)
        except ListenBrainzFetchError as e:
            logger.error(str(e))
            failures.append(username)
            continue

        output_file = output_dir / f"{username}_listens.json"
        with open(output_file, "w") as f:
            json.dump(listens, f, indent=2)

        logger.info(f"Saved {len(listens)} listens to {output_file}")

        bucket = os.getenv("AWS_S3_BUCKET")
        if bucket:
            from src.s3_utils import upload_file
            s3_key = f"data/raw/{output_file.name}"
            upload_file(output_file, bucket, s3_key)

    if failures:
        logger.warning(
            f"Harvest incomplete: {len(failures)}/{len(usernames)} users failed "
            f"({', '.join(failures)}). Continuing with the users that succeeded."
        )
    if usernames and len(failures) == len(usernames):
        raise ListenBrainzFetchError(
            "ListenBrainz harvest failed for every configured user "
            f"({', '.join(failures)}). Check the logs above for the raw responses."
        )


if __name__ == "__main__":
    main()
