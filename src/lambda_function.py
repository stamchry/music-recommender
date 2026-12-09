import os
import sys
import ctypes

# Pre-load packaged OpenMP shared library (libgomp) when running inside AWS Lambda container
if os.path.exists("/var/task/lib/libgomp.so.1"):
    try:
        ctypes.CDLL("/var/task/lib/libgomp.so.1", mode=ctypes.RTLD_GLOBAL)
    except Exception as e:
        print(f"Notice: pre-loading libgomp encountered: {e}")

import json
import time
import pickle
import hashlib
import logging
import re
from pathlib import Path
from collections import Counter
from urllib.parse import urlsplit
import requests
import numpy as np
import scipy.sparse as sparse
from dotenv import load_dotenv

from src.artist_metadata import load_artist_metadata, musicbrainz_url
from src.config import SCORE_NORM_EXPONENT
from src.scoring import apply_norm_damping, item_norms, norm_percentiles

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Warm-RAM Cache: Keeps loaded models in memory across repeated Lambda invocations for <50ms response times
MODEL_CACHE = {}

# ListenBrainz requires a descriptive User-Agent with a contact point; requests
# using the default "python-requests/x.y" can be blocked by their anti-bot gateway.
LISTENBRAINZ_USER_AGENT = "MusicRecommender/0.1 ( https://github.com/stamchry/music-recommender )"
LISTENBRAINZ_SESSION = requests.Session()
LISTENBRAINZ_CHALLENGE_URL = "https://listenbrainz.org/__meb_verify"


class ListenBrainzUnavailable(RuntimeError):
    """Raised when ListenBrainz cannot return JSON, including its browser challenge."""


def get_listenbrainz_headers():
    headers = {
        "User-Agent": LISTENBRAINZ_USER_AGENT,
        "Accept": "application/json",
    }
    token = os.getenv("LISTENBRAINZ_TOKEN")
    if token:
        headers["Authorization"] = f"Token {token}"
    return headers


def is_listenbrainz_challenge(response):
    text = getattr(response, "text", "") or ""
    return isinstance(text, str) and "Verifying your browser" in text and "__meb_verify" in text


def solve_listenbrainz_challenge(response):
    """Solve MetaBrainz's proof-of-work browser check and keep the verification cookie."""
    text = response.text
    c_match = re.search(r'const c="([^"]+)"', text)
    t_match = re.search(r',t="([^"]+)"', text)
    d_match = re.search(r',d=(\d+)', text)
    if not (c_match and t_match and d_match):
        return False

    challenge, timestamp = c_match.group(1), t_match.group(1)
    difficulty = int(d_match.group(1))
    prefix = "0" * difficulty

    # The challenge asks for a nonce whose SHA-256 digest starts with `difficulty` zeros.
    for nonce in range(5_000_000):
        digest = hashlib.sha256(f"{challenge}{nonce}".encode()).hexdigest()
        if digest.startswith(prefix):
            parsed = urlsplit(response.url)
            target = parsed.path + (f"?{parsed.query}" if parsed.query else "")
            headers = get_listenbrainz_headers()
            headers.update({
                "Accept": "text/html,application/xhtml+xml",
                "Origin": "https://api.listenbrainz.org",
                "Referer": response.url,
                "Content-Type": "application/x-www-form-urlencoded",
            })
            try:
                verify = LISTENBRAINZ_SESSION.post(
                    LISTENBRAINZ_CHALLENGE_URL,
                    data={
                        "c": challenge,
                        "t": timestamp,
                        "n": str(nonce),
                        "r": target,
                        "d": str(difficulty),
                    },
                    headers=headers,
                    timeout=10,
                    allow_redirects=False,
                )
            except requests.RequestException as exc:
                logger.warning("ListenBrainz verification request failed: %s", exc)
                return False
            return verify.status_code in (200, 302)

    logger.warning("ListenBrainz challenge was not solved within the nonce limit.")
    return False


def listenbrainz_get(url, params=None, timeout=10):
    """GET JSON from ListenBrainz, handling challenges and one transient retry."""
    headers = get_listenbrainz_headers()
    last_error = None

    for attempt in range(2):
        try:
            response = requests.get(url, params=params, timeout=timeout, headers=headers)
        except requests.RequestException as exc:
            last_error = exc
            if attempt == 0:
                time.sleep(0.5)
                continue
            raise ListenBrainzUnavailable("ListenBrainz request failed. Try again shortly.") from exc

        if response.status_code == 429 and attempt == 0:
            wait = response.headers.get("Retry-After", "0.5")
            try:
                wait = min(float(wait), 2.0)
            except (TypeError, ValueError):
                wait = 0.5
            time.sleep(wait)
            continue

        if is_listenbrainz_challenge(response):
            logger.info("ListenBrainz returned a browser-verification challenge; solving it.")
            if not solve_listenbrainz_challenge(response):
                raise ListenBrainzUnavailable(
                    "ListenBrainz is temporarily requiring browser verification. Try again shortly."
                )
            try:
                response = LISTENBRAINZ_SESSION.get(url, params=params, timeout=timeout, headers=headers)
            except requests.RequestException as exc:
                last_error = exc
                if attempt == 0:
                    time.sleep(0.5)
                    continue
                raise ListenBrainzUnavailable("ListenBrainz request failed. Try again shortly.") from exc
            if is_listenbrainz_challenge(response):
                raise ListenBrainzUnavailable(
                    "ListenBrainz is temporarily requiring browser verification. Try again shortly."
                )

        if response.status_code == 429:
            raise ListenBrainzUnavailable("ListenBrainz rate limit reached. Try again shortly.")
        return response

    raise ListenBrainzUnavailable("ListenBrainz request failed. Try again shortly.") from last_error

def get_model_and_mappings():
    """
    Load serialized ALS model and mappings.
    Tries local disk first (for dev/testing), then falls back to downloading from AWS S3 (for Lambda production).
    """
    if 'model' in MODEL_CACHE and 'mappings' in MODEL_CACHE:
        return MODEL_CACHE['model'], MODEL_CACHE['mappings']
        
    base_dir = Path(__file__).resolve().parent.parent
    local_model = base_dir / "models" / "als_model.pkl"
    local_mappings = base_dir / "models" / "mappings.pkl"
    local_metadata = base_dir / "models" / "artist_metadata.pkl"
    
    # Check local models directory first
    if local_model.exists() and local_mappings.exists():
        logger.info("Loading model artifacts from local disk...")
        with open(local_model, "rb") as f:
            model = pickle.load(f)
        with open(local_mappings, "rb") as f:
            mappings = pickle.load(f)
        metadata = load_artist_metadata(local_metadata)
    else:
        # We are in AWS Lambda or cloud environment - download lightweight artifacts from S3 to /tmp
        logger.info("Local models not found. Fetching from AWS S3 into /tmp storage...")
        import boto3
        bucket_name = os.getenv("AWS_S3_BUCKET")
        if not bucket_name:
            raise RuntimeError("AWS_S3_BUCKET environment variable not configured and local models not found.")
            
        s3 = boto3.client("s3")
        tmp_model = "/tmp/als_model.pkl"
        tmp_mappings = "/tmp/mappings.pkl"
        tmp_metadata = "/tmp/artist_metadata.pkl"
        
        s3.download_file(bucket_name, "models/als_model.pkl", tmp_model)
        s3.download_file(bucket_name, "models/mappings.pkl", tmp_mappings)
        try:
            s3.download_file(bucket_name, "models/artist_metadata.pkl", tmp_metadata)
        except Exception as exc:
            logger.info("Artist metadata sidecar not available in S3 (%s); continuing without it.", exc)
            metadata = {}
        else:
            metadata = load_artist_metadata(tmp_metadata)
        
        with open(tmp_model, "rb") as f:
            model = pickle.load(f)
        with open(tmp_mappings, "rb") as f:
            mappings = pickle.load(f)

    # Item norms are useful for diagnostics and for keeping autocomplete
    # popularity ordering unchanged after damping.
    score_exponent = float(os.getenv("SCORE_NORM_EXPONENT", SCORE_NORM_EXPONENT))
    raw_norms = item_norms(model.item_factors)
    MODEL_CACHE['item_norms'] = raw_norms
    MODEL_CACHE['item_norm_percentiles'] = norm_percentiles(raw_norms)
    MODEL_CACHE['score_norm_exponent'] = score_exponent
    apply_norm_damping(model, score_exponent)
    logger.info(
        "Applied item-norm damping (exponent=%.2f); catalog=%d items.",
        score_exponent,
        len(mappings['artist_cat']),
    )

    # Cache in warm Lambda RAM
    MODEL_CACHE['model'] = model
    MODEL_CACHE['mappings'] = mappings
    MODEL_CACHE['artist_metadata'] = metadata
    return model, mappings

def fetch_user_artist_profile(username, max_artists=50):
    """
    Fetch pre-computed all-time top artist counts for a user from the ListenBrainz stats engine.
    Avoids single-album bias without downloading the user's full listen log.
    If the stats engine returns 204 No Content (uncalculated) or empty, falls back
    to aggregating recent scrobbles from the /listens endpoint.
    """
    stats_url = f"https://api.listenbrainz.org/1/stats/user/{username}/artists"
    params = {"count": max_artists}
    logger.info(f"Querying live ListenBrainz profile stats for {username}...")
    
    try:
        response = listenbrainz_get(stats_url, params=params, timeout=10)
        if response.status_code == 200 and response.text.strip():
            data = response.json()
            artists = data.get("payload", {}).get("artists", [])
            if artists:
                return artists
        elif response.status_code not in (200, 204, 404):
            response.raise_for_status()
    except ListenBrainzUnavailable:
        raise
    except Exception as e:
        logger.warning(f"Stats endpoint lookup failed for {username}: {e}. Trying raw listens fallback...")

    # Fallback: query user recent listens and aggregate top artists
    logger.info(f"Falling back to recent listens scrobbles for {username}...")
    listens_url = f"https://api.listenbrainz.org/1/user/{username}/listens"
    try:
        listens_resp = listenbrainz_get(listens_url, params={"count": 100}, timeout=10)
        if listens_resp.status_code == 404:
            return []
        listens_resp.raise_for_status()
        if not listens_resp.text.strip():
            return []
        listens_data = listens_resp.json()
        listens = listens_data.get("payload", {}).get("listens", [])
        if not listens:
            return []
            
        counts = Counter()
        for item in listens:
            artist = item.get("track_metadata", {}).get("artist_name")
            if artist:
                counts[artist] += 1
                
        return [
            {"artist_name": artist, "listen_count": count}
            for artist, count in counts.most_common(max_artists)
        ]
    except ListenBrainzUnavailable:
        raise
    except Exception as e:
        logger.warning(f"Listens fallback lookup failed for {username}: {e}")
        return []

def search_artist_catalog(query_prefix, limit=10):
    """
    Fast case-insensitive prefix and substring search across our warm RAM S3 artist dictionary.
    Sorted by latent embedding vector norm (popularity/interaction frequency) so famous artists pop up first!
    """
    model, mappings = get_model_and_mappings()
    artist_cat = mappings['artist_cat']
    query_clean = query_prefix.strip().lower()
    if not query_clean:
        return []
        
    candidate_indices = []
    for idx, name in enumerate(artist_cat):
        name_str = str(name).lower()
        if name_str.startswith(query_clean) or (len(query_clean) >= 3 and query_clean in name_str):
            candidate_indices.append(idx)
            if len(candidate_indices) >= 200:
                break
                
    # Sort matches by the original latent-embedding norm (a popularity proxy).
    # Use the pre-damping norms so autocomplete ordering does not change when
    # the scoring exponent is tuned.
    raw_norms = MODEL_CACHE.get("item_norms")
    if candidate_indices:
        if raw_norms is not None and len(raw_norms) > max(candidate_indices):
            candidate_indices.sort(key=lambda idx: float(raw_norms[idx]), reverse=True)
        elif hasattr(model, "item_factors"):
            candidate_indices.sort(key=lambda idx: float(np.linalg.norm(model.item_factors[idx])), reverse=True)
        
    return [str(artist_cat[idx]) for idx in candidate_indices[:limit]]

def predict_recommendations(username=None, custom_artists=None, n_recommendations=10):
    """
    Perform on-the-fly Collaborative Filtering recommendation via Matrix Folding-In.
    Supports traditional ListenBrainz profiles OR real-time custom studio mixer artist profiles with +/- ratings!
    """
    model, mappings = get_model_and_mappings()
    artist_cat = mappings['artist_cat']
    
    plays = []
    indices = []
    matched_artists = []
    
    negative_indices = []
    negative_weights = []
    
    # Mode A: Interactive Custom Artist Profile (with positive/negative ratings)
    if custom_artists:
        display_name = username or "Studio Custom Profile"
        for item in custom_artists:
            name = item.get("name", item.get("artist_name"))
            rating = float(item.get("rating", item.get("weight", 5.0)))
            if name in artist_cat:
                idx = artist_cat.get_loc(name)
                if rating >= 0:
                    plays.append(float(rating))
                    indices.append(idx)
                    matched_artists.append({"name": name, "plays": int(rating), "rating_type": "positive"})
                else:
                    negative_indices.append(idx)
                    negative_weights.append(float(rating))
                    matched_artists.append({"name": name, "plays": int(rating), "rating_type": "negative"})
            else:
                logger.warning(f"Custom artist '{name}' not found in trained acoustic dictionary.")
    # Mode B: Classic ListenBrainz REST API profile fetch
    else:
        display_name = username or os.getenv("LISTENBRAINZ_USERNAME", "trampakulas")
        user_artists = fetch_user_artist_profile(display_name, max_artists=50)
        if not user_artists:
            raise ValueError(f"No listening history found for user '{display_name}' on ListenBrainz.")
        for item in user_artists:
            name = item.get("artist_name")
            count = item.get("listen_count", 1)
            if name in artist_cat:
                idx = artist_cat.get_loc(name)
                plays.append(float(count))
                indices.append(idx)
                matched_artists.append({"name": name, "plays": count, "rating_type": "positive"})
                
    if not plays:
        raise ValueError("No matching positively liked artists found to build recommendation vector.")
        
    user_sparse = sparse.csr_matrix(
        (plays, ([0] * len(plays), indices)), 
        shape=(1, len(artist_cat))
    )
    
    # 3. Apply instantaneous ALS Matrix Folding-In (recalculate_user=True)
    # If negative feedback exists, fetch an expanded candidate pool for similarity damping
    fetch_n = max(n_recommendations * 5, 50) if negative_indices else n_recommendations
    logger.info(f"Computing linear algebra matrix folding-in projection across {len(artist_cat):,} artist factors...")
    
    ids, scores = model.recommend(
        0,  # Temporary virtual user ID for projection (read-only against global matrix)
        user_sparse,
        N=fetch_n,
        recalculate_user=True,
        filter_already_liked_items=True
    )
    
    # 4. Apply vector cosine distance damping for negatively rated artists!
    if negative_indices and len(ids) > 0:
        item_factors = model.item_factors
        cand_list = list(zip(ids, scores))
        adjusted = []
        for cand_idx, score in cand_list:
            if cand_idx in negative_indices or cand_idx in indices:
                continue  # Skip any explicitly added artists
            cand_vec = item_factors[cand_idx]
            norm_c = np.linalg.norm(cand_vec) + 1e-9
            
            total_penalty = 0.0
            for neg_idx, neg_weight in zip(negative_indices, negative_weights):
                neg_vec = item_factors[neg_idx]
                norm_n = np.linalg.norm(neg_vec) + 1e-9
                cosine_sim = np.dot(cand_vec, neg_vec) / (norm_c * norm_n)
                if cosine_sim > 0:
                    total_penalty += abs(neg_weight) * float(cosine_sim) * 0.35
                    
            adjusted.append((cand_idx, float(score - total_penalty)))
        adjusted.sort(key=lambda x: x[1], reverse=True)
        ids = [x[0] for x in adjusted[:n_recommendations]]
        scores = [x[1] for x in adjusted[:n_recommendations]]
    else:
        ids = ids[:n_recommendations]
        scores = scores[:n_recommendations]
    
    metadata_map = MODEL_CACHE.get("artist_metadata", {})
    raw_norms = MODEL_CACHE.get("item_norms")
    norm_pcts = MODEL_CACHE.get("item_norm_percentiles")

    recommendations = []
    for i, (artist_idx, score) in enumerate(zip(ids, scores)):
        artist_name = str(artist_cat[artist_idx])
        meta = metadata_map.get(artist_name, {})
        rec = {
            "rank": i + 1,
            "artist": artist_name,
            "confidence": round(float(score), 4),
        }
        if meta:
            rec["metadata"] = {
                "mbid": meta.get("mbid"),
                "type": meta.get("type"),
                "disambiguation": meta.get("disambiguation", ""),
                "tags": meta.get("tags", []),
                "content_type": meta.get("content_type", "unknown"),
                "ambiguous": bool(meta.get("ambiguous", False)),
                "musicbrainz_url": musicbrainz_url(meta.get("mbid")),
            }
        if raw_norms is not None and norm_pcts is not None:
            rec["item_norm_percentile"] = round(float(norm_pcts[artist_idx]), 2)
        recommendations.append(rec)
        
    return {
        "username": display_name,
        "total_catalog_artists": len(artist_cat),
        "total_community_users": len(mappings.get("user_cat", [])),
        "profile_matches_found": len(matched_artists),
        "top_scrobbles_sampled": matched_artists[:10],
        "recommendations": recommendations,
        "scoring": {
            "norm_exponent": MODEL_CACHE.get("score_norm_exponent", SCORE_NORM_EXPONENT),
            "metadata_entries": len(metadata_map),
        },
    }

def lambda_handler(event, context=None):
    """
    AWS Lambda entry point for serverless real-time inference over HTTP API Gateway or Function URLs.
    Supports autocomplete queries, custom artist rating mixers, and classic ListenBrainz accounts.
    """
    load_dotenv(override=True)
    params = event.get("queryStringParameters", {}) or {}
    
    # Handle Real-Time Catalog Autocomplete Request
    if "autocomplete" in params:
        query_text = params.get("autocomplete", "").strip()
        matches = search_artist_catalog(query_text, limit=10)
        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"query": query_text, "matches": matches}, ensure_ascii=False)
        }
        
    start_time = time.time()
    username = None
    try:
        custom_artists = None
        username = params.get("username")
        
        # Parse JSON POST body if submitted by the custom artist mix
        if event.get("body"):
            try:
                body_data = json.loads(event["body"])
                if isinstance(body_data, dict):
                    if "autocomplete" in body_data:
                        matches = search_artist_catalog(body_data["autocomplete"], limit=10)
                        return {
                            "statusCode": 200,
                            "headers": {"Content-Type": "application/json"},
                            "body": json.dumps({"query": body_data["autocomplete"], "matches": matches}, ensure_ascii=False)
                        }
                    if "artists" in body_data:
                        custom_artists = body_data["artists"]
                    if "username" in body_data and not username:
                        username = body_data["username"]
            except Exception as parse_err:
                logger.warning(f"Could not parse JSON POST body: {parse_err}")

        # Parse GET parameter ?artists=Daft Punk:5,Kraftwerk:3,Black Sabbath:-5
        if not custom_artists and params.get("artists"):
            artists_raw = params.get("artists")
            custom_artists = []
            for part in artists_raw.split(","):
                part_clean = part.strip()
                if not part_clean:
                    continue
                if ":" in part_clean:
                    pieces = part_clean.rsplit(":", 1)
                    try:
                        custom_artists.append({"name": pieces[0].strip(), "rating": float(pieces[1])})
                    except ValueError:
                        custom_artists.append({"name": pieces[0].strip(), "rating": 5.0})
                else:
                    custom_artists.append({"name": part_clean, "rating": 5.0})

        if not custom_artists and not username:
            username = os.getenv("LISTENBRAINZ_USERNAME", "trampakulas")

        results = predict_recommendations(username=username, custom_artists=custom_artists, n_recommendations=10)
        elapsed_ms = round((time.time() - start_time) * 1000, 2)
        results["execution_time_ms"] = elapsed_ms
        
        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps(results, ensure_ascii=False, indent=2)
        }
    except ListenBrainzUnavailable as lbe:
        logger.warning("ListenBrainz unavailable: %s", lbe)
        return {
            "statusCode": 503,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": str(lbe), "username": str(username or "Custom Mixer")})
        }
    except ValueError as ve:
        logger.warning(f"Inference warning: {ve}")
        return {
            "statusCode": 404,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": str(ve), "username": str(username or 'Custom Mixer')})
        }
    except Exception as e:
        logger.exception("Unexpected error during cloud recommendation inference.")
        return {
            "statusCode": 500,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": "Internal server error during recommendation projection."})
        }

if __name__ == "__main__":
    # Local developer simulation for rapid verification!
    print("--- 1. TESTING AUTOCOMPLETE ENDPOINT LOCALLY ---")
    mock_auto = {"queryStringParameters": {"autocomplete": "mic"}}
    auto_res = lambda_handler(mock_auto)
    print("Autocomplete response:", auto_res["body"])
    
    print("\n--- 2. TESTING CUSTOM ARTIST MIX WITH POSITIVE/NEGATIVE RATINGS ---")
    mock_custom = {"queryStringParameters": {"artists": "Michael Jackson:5,Elvis Presley:4,Black Sabbath:-5"}}
    custom_res = lambda_handler(mock_custom)
    print("Custom Recommendations status:", custom_res["statusCode"])
    print("Body:", custom_res["body"])
