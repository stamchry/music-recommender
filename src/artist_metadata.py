"""Build and load the artist metadata sidecar.

The recommender is name-keyed, so a display string such as ``Die drei ???``
can in principle refer to an audio-drama series, a book, or a YouTube channel.
The sidecar keeps the resolved MusicBrainz identity and a coarse content type
next to the name, without changing the model's item key.

The builder is intentionally conservative:

* an MBID is only used when a listen maps to exactly one artist credit (the
  cleaning step already enforces that);
* if several MBIDs share a name, the most common one is chosen and the entry
  is marked ``ambiguous``;
* MusicBrainz lookups are rate-limited (1 request/second) and cached in the
  output file, so re-runs only fetch new entries.
"""

from __future__ import annotations

import logging
import pickle
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import requests

logger = logging.getLogger(__name__)

MUSICBRAINZ_USER_AGENT = (
    "MusicRecommender/0.1 ( https://github.com/stamchry/music-recommender )"
)
MUSICBRAINZ_ARTIST_URL = "https://musicbrainz.org/ws/2/artist/{mbid}"
MUSICBRAINZ_SEARCH_URL = "https://musicbrainz.org/ws/2/artist/"

AUDIO_DRAMA_TAGS = {
    "audio drama",
    "audio play",
    "hörspiel",
    "hoerspiel",
    "radio drama",
    "radio play",
}
AUDIOBOOK_TAGS = {"audiobook", "audio book", "hörbuch", "hoerbuch"}
SPOKEN_WORD_TAGS = {"spoken word", "poetry", "podcast", "speech", "lecture"}
MUSIC_TYPES = {"group", "person", "orchestra", "choir"}


def classify_content_type(mb_type: str | None, tags: Iterable[str] | None) -> str:
    """Map MusicBrainz type/tags to a coarse content type."""
    tag_set = {str(tag).strip().lower() for tag in (tags or []) if str(tag).strip()}

    if tag_set & AUDIO_DRAMA_TAGS:
        return "audio_drama"
    if tag_set & AUDIOBOOK_TAGS:
        return "audiobook"
    if tag_set & SPOKEN_WORD_TAGS:
        return "spoken_word"
    if (mb_type or "").strip().lower() in MUSIC_TYPES:
        return "music"
    return "unknown"


def musicbrainz_url(mbid: str | None) -> str | None:
    return f"https://musicbrainz.org/artist/{mbid}" if mbid else None


def _session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": MUSICBRAINZ_USER_AGENT, "Accept": "application/json"})
    return session


def _get_with_retries(
    session: requests.Session,
    url: str,
    params: dict,
    attempts: int = 3,
) -> requests.Response | None:
    """GET with a small backoff for MusicBrainz's rate-limit responses."""
    for attempt in range(attempts):
        try:
            response = session.get(url, params=params, timeout=15)
        except requests.RequestException as exc:
            logger.warning("MusicBrainz request failed (%s); retrying.", exc)
            time.sleep(1.0 * (attempt + 1))
            continue
        if response.status_code in (429, 503):
            time.sleep(2.0 * (attempt + 1))
            continue
        return response
    return None


def _lucene_escape(value: str) -> str:
    """Escape Lucene metacharacters in a free-text artist name."""
    return re.sub(r'([+\-!(){}\[\]^"~*?:\\/])', r"\\\1", value)


def fetch_artist_by_mbid(mbid: str, session: requests.Session | None = None) -> dict | None:
    """Fetch type, disambiguation and tags for an artist MBID."""
    session = session or _session()
    response = _get_with_retries(
        session,
        MUSICBRAINZ_ARTIST_URL.format(mbid=mbid),
        {"inc": "tags", "fmt": "json"},
    )
    if response is None:
        logger.warning("MusicBrainz artist lookup failed for %s after retries.", mbid)
        return None
    if response.status_code != 200:
        logger.warning("MusicBrainz artist lookup failed for %s: HTTP %s", mbid, response.status_code)
        return None
    try:
        data = response.json()
    except ValueError as exc:
        logger.warning("MusicBrainz artist lookup returned invalid JSON for %s: %s", mbid, exc)
        return None

    tags = [tag.get("name", "") for tag in data.get("tags", []) if tag.get("name")]
    return {
        "mbid": data.get("id") or mbid,
        "name": data.get("name"),
        "type": data.get("type"),
        "disambiguation": data.get("disambiguation") or "",
        "tags": tags,
        "content_type": classify_content_type(data.get("type"), tags),
        "source": "mbid",
    }


def search_artist_by_name(name: str, session: requests.Session | None = None) -> dict | None:
    """Best-effort fallback for catalogs that predate MBID retention."""
    session = session or _session()
    response = _get_with_retries(
        session,
        MUSICBRAINZ_SEARCH_URL,
        {"query": f'artist:"{_lucene_escape(name)}"', "fmt": "json", "limit": 1},
    )
    if response is None or response.status_code != 200:
        return None
    try:
        artists = response.json().get("artists", [])
    except ValueError:
        return None

    if not artists:
        return None
    best = artists[0]
    # The search endpoint includes a confidence score (0-100).  Avoid attaching
    # a wrong identity to an ambiguous name.
    if int(best.get("score", 0) or 0) < 90:
        return None
    # Search can return a related act ("Peter & Die TKKG-Bande" for "TKKG").
    # Only accept an exact name match when we are guessing from a name alone.
    if (best.get("name") or "").strip().casefold() != name.strip().casefold():
        logger.info("MusicBrainz search for %r returned a different name (%r); skipping.", name, best.get("name"))
        return None

    tags = [tag.get("name", "") for tag in best.get("tags", []) if tag.get("name")]
    return {
        "mbid": best.get("id"),
        "name": best.get("name"),
        "type": best.get("type"),
        "disambiguation": best.get("disambiguation") or "",
        "tags": tags,
        "content_type": classify_content_type(best.get("type"), tags),
        "source": "search",
    }


def _load_existing(output_path: Path) -> dict:
    if not output_path.exists():
        return {}
    try:
        with open(output_path, "rb") as f:
            data = pickle.load(f)
        if not isinstance(data, dict):
            return {}
        # Drop old name-search guesses whose returned MusicBrainz name did not
        # match the catalog name.  MBID-backed entries are authoritative and
        # may legitimately use a different canonical name.
        return {
            name: entry
            for name, entry in data.items()
            if entry.get("source") != "search"
            or (entry.get("name") or "").strip().casefold() == str(name).strip().casefold()
        }
    except Exception as exc:
        logger.warning("Could not read existing metadata file %s: %s", output_path, exc)
        return {}


def _artist_mbid_rows(parquet_path: Path, has_artist_mbid: bool) -> list[tuple[str, str | None, int]]:
    import duckdb

    con = duckdb.connect()
    try:
        mbid_select = "artist_mbid" if has_artist_mbid else "NULL::VARCHAR AS artist_mbid"
        return con.execute(
            f"""
            SELECT artist_name, {mbid_select}, COUNT(*) AS plays
            FROM read_parquet(?)
            GROUP BY 1, 2
            """,
            [str(parquet_path)],
        ).fetchall()
    finally:
        con.close()


def _has_artist_mbid_column(parquet_path: Path) -> bool:
    import duckdb

    con = duckdb.connect()
    try:
        columns = con.execute(
            "SELECT column_name FROM (DESCRIBE SELECT * FROM read_parquet(?))",
            [str(parquet_path)],
        ).fetchall()
        return any(row[0] == "artist_mbid" for row in columns)
    finally:
        con.close()


def _top_items_by_norm(model_dir: Path | None) -> list[str]:
    if not model_dir:
        return []
    model_file = model_dir / "als_model.pkl"
    mappings_file = model_dir / "mappings.pkl"
    if not model_file.exists() or not mappings_file.exists():
        return []
    try:
        import numpy as np

        with open(model_file, "rb") as f:
            model = pickle.load(f)
        with open(mappings_file, "rb") as f:
            mappings = pickle.load(f)
        norms = np.linalg.norm(model.item_factors, axis=1)
        order = np.argsort(-norms)
        return [str(mappings["artist_cat"][idx]) for idx in order]
    except Exception as exc:
        logger.warning("Could not rank catalog by item norm: %s", exc)
        return []


def build_artist_metadata(
    parquet_path: str | Path,
    model_dir: str | Path | None,
    output_path: str | Path,
    limit: int = 200,
    enrich: bool = True,
    session: requests.Session | None = None,
    sleep_seconds: float = 1.05,
) -> dict:
    """Build ``artist_metadata.pkl`` from a training parquet.

    ``limit`` is the number of catalog entries enriched through the MusicBrainz
    API.  The identity map itself is built for every name that has an MBID.
    """
    parquet_path = Path(parquet_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_dir = Path(model_dir) if model_dir else None

    has_mbid = _has_artist_mbid_column(parquet_path)
    if not has_mbid:
        logger.warning(
            "Training parquet has no artist_mbid column; falling back to name search for top items."
        )

    rows = _artist_mbid_rows(parquet_path, has_mbid)
    candidates: dict[str, dict[str, int]] = defaultdict(dict)
    totals: dict[str, int] = defaultdict(int)
    for name, mbid, plays in rows:
        if not name:
            continue
        name = str(name)
        totals[name] += int(plays or 0)
        if mbid:
            candidates[name][str(mbid)] = candidates[name].get(str(mbid), 0) + int(plays or 0)

    metadata: dict[str, dict] = _load_existing(output_path)

    # Resolve the primary MBID for every name that has one.
    for name, mbid_counts in candidates.items():
        if not mbid_counts:
            continue
        primary_mbid, primary_plays = max(mbid_counts.items(), key=lambda kv: kv[1])
        existing = metadata.get(name, {})
        metadata[name] = {
            **existing,
            "mbid": primary_mbid,
            "ambiguous": len(mbid_counts) > 1,
            "mbid_variants": len(mbid_counts),
            "content_type": existing.get("content_type", "unknown"),
            "source": existing.get("source", "mbid"),
        }

    if not enrich:
        with open(output_path, "wb") as f:
            pickle.dump(metadata, f)
        logger.info("Wrote %d artist metadata entries to %s (no enrichment).", len(metadata), output_path)
        return metadata

    # Enrich the most relevant names first: highest play volume plus the items
    # with the largest ALS factor norms (the ones most likely to be recommended).
    by_plays = sorted(totals, key=lambda n: totals[n], reverse=True)
    by_norm = _top_items_by_norm(model_dir)
    ordered: list[str] = []
    seen: set[str] = set()
    for name in by_norm + by_plays:
        if name in totals and name not in seen:
            seen.add(name)
            ordered.append(name)
        if len(ordered) >= limit:
            break

    session = session or _session()
    fetched = 0
    consecutive_failures = 0
    for i, name in enumerate(ordered, 1):
        if name not in totals:
            continue
        entry = metadata.get(name, {})
        if entry.get("source") in ("mbid", "search") and "tags" in entry:
            continue
        try:
            mbid = entry.get("mbid")
            result = fetch_artist_by_mbid(mbid, session=session) if mbid else None
            if result is None:
                result = search_artist_by_name(name, session=session)
            if result is None:
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    logger.warning(
                        "Stopping MusicBrainz enrichment after %d consecutive failures.",
                        consecutive_failures,
                    )
                    break
                continue
            consecutive_failures = 0
            result["ambiguous"] = entry.get("ambiguous", False)
            result["mbid_variants"] = entry.get("mbid_variants", 1)
            metadata[name] = result
            fetched += 1
        finally:
            if i < len(ordered):
                time.sleep(sleep_seconds)

    with open(output_path, "wb") as f:
        pickle.dump(metadata, f)

    logger.info(
        "Wrote %d artist metadata entries to %s (%d enriched this run).",
        len(metadata),
        output_path,
        fetched,
    )
    return metadata


def load_artist_metadata(path: str | Path) -> dict:
    """Load the sidecar, returning an empty mapping when it is absent."""
    path = Path(path)
    if not path.exists():
        return {}
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
        if not isinstance(data, dict):
            return {}
        return {
            name: entry
            for name, entry in data.items()
            if entry.get("source") != "search"
            or (entry.get("name") or "").strip().casefold() == str(name).strip().casefold()
        }
    except Exception as exc:
        logger.warning("Could not load artist metadata from %s: %s", path, exc)
        return {}
