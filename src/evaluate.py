"""Temporal offline evaluation for the artist recommender.

The evaluation deliberately mirrors inference: a temporary ALS model is trained
on the earlier portion of the listening window and every user profile is folded
in with ``recalculate_user=True``.  It reports not only ranking quality but also
the popularity/norm bias that produced the ``Die drei ???`` failure:

* precision, recall, NDCG and MAP at K;
* catalog coverage and novelty;
* mean item-norm percentile of recommendations;
* share of recommendations in the top 0.1% by norm;
* how often a recommendation is "norm-explained" (high norm, low cosine);
* content-type mix from the artist metadata sidecar.

Run with::

    python -m src.evaluate --sample-users 2000

The command retrains on the temporal train split.  It is intentionally separate
from the weekly retraining job so it cannot silently slow down production.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import copy
import json
import logging
import math
import pickle
import random
import time
from pathlib import Path

import duckdb
import numpy as np
import scipy.sparse as sparse
from dotenv import load_dotenv
from implicit.als import AlternatingLeastSquares

load_dotenv(override=True)

from src.artist_metadata import load_artist_metadata
from src.config import (
    ALS_FACTORS,
    ALS_ITERATIONS,
    ALS_REGULARIZATION,
    ALS_RANDOM_STATE,
    EVAL_P_VALUES,
    EVAL_SAMPLE_USERS,
    EVAL_TEST_FRACTION,
    MIN_ARTIST_PLAYS,
    MIN_USER_PLAYS,
    SCORE_NORM_EXPONENT,
)
from src.run_manifest import sha256_file
from src.scoring import apply_norm_damping, item_norms, norm_percentiles

logger = logging.getLogger(__name__)


def temporal_split(
    parquet_path: str | Path,
    sample_users: int,
    test_fraction: float,
    min_user_plays: int,
    min_artist_plays: int,
    seed: int = 42,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, list[str], list[str]]:
    """Build train/test count matrices using a global timestamp cutoff.

    Returns ``(train, test, user_names, artist_names)``.  Users are sampled from
    active users that have at least one held-out interaction.
    """
    parquet_path = Path(parquet_path)
    con = duckdb.connect()
    try:
        columns = {
            row[0]
            for row in con.execute(
                "SELECT column_name FROM (DESCRIBE SELECT * FROM read_parquet(?))",
                [str(parquet_path)],
            ).fetchall()
        }
        has_timestamp = "listened_at" in columns
        if not has_timestamp:
            raise ValueError(
                "Temporal evaluation requires a 'listened_at' column in the parquet. "
                "Use the cleaned pipeline output, not an aggregated matrix."
            )
        cutoff = con.execute(
            "SELECT quantile_cont(listened_at, ?) FROM read_parquet(?) WHERE listened_at IS NOT NULL",
            [1.0 - test_fraction, str(parquet_path)],
        ).fetchone()[0]
        time_filter = "listened_at IS NOT NULL"

        if has_timestamp:
            eligible_sql = f"""
                SELECT user_name
                FROM read_parquet(?)
                WHERE {time_filter} AND listened_at < ?
                GROUP BY 1
                HAVING COUNT(*) >= ?
                INTERSECT
                SELECT DISTINCT user_name
                FROM read_parquet(?)
                WHERE {time_filter} AND listened_at >= ?
            """
            eligible = con.execute(
                eligible_sql,
                [str(parquet_path), cutoff, min_user_plays, str(parquet_path), cutoff],
            ).fetchall()
        else:
            eligible = con.execute(
                f"""
                SELECT user_name FROM read_parquet(?) WHERE {time_filter}
                GROUP BY 1 HAVING COUNT(*) >= ?
                """,
                [str(parquet_path), min_user_plays],
            ).fetchall()

        users = sorted({row[0] for row in eligible if row[0]})
        if not users:
            raise ValueError("No eligible users found for evaluation.")
        rng = random.Random(seed)
        if len(users) > sample_users:
            users = sorted(rng.sample(users, sample_users))

        con.execute("CREATE TEMP TABLE sample_users (user_name VARCHAR)")
        con.executemany("INSERT INTO sample_users VALUES (?)", [(u,) for u in users])

        if has_timestamp:
            train_where = f"{time_filter} AND listened_at < ?"
            test_where = f"{time_filter} AND listened_at >= ?"
            train_params = [str(parquet_path), cutoff]
            test_params = [str(parquet_path), cutoff]
        else:
            train_where = time_filter
            test_where = time_filter
            train_params = [str(parquet_path)]
            test_params = [str(parquet_path)]

        con.execute(
            f"""
            CREATE TEMP TABLE train_counts AS
            SELECT user_name, artist_name, COUNT(*) AS plays
            FROM read_parquet(?)
            WHERE {train_where}
              AND user_name IN (SELECT user_name FROM sample_users)
            GROUP BY 1, 2
            """,
            train_params,
        )
        con.execute(
            f"""
            CREATE TEMP TABLE test_counts AS
            SELECT user_name, artist_name, COUNT(*) AS plays
            FROM read_parquet(?)
            WHERE {test_where}
              AND user_name IN (SELECT user_name FROM sample_users)
            GROUP BY 1, 2
            """,
            test_params,
        )
        con.execute(
            """
            CREATE TEMP TABLE meaningful_artists AS
            SELECT artist_name
            FROM train_counts
            GROUP BY 1
            HAVING SUM(plays) >= ?
            """,
            [min_artist_plays],
        )

        train_df = con.execute(
            """
            SELECT t.user_name, t.artist_name, t.plays
            FROM train_counts t
            JOIN meaningful_artists a USING (artist_name)
            """
        ).df()
        test_df = con.execute(
            """
            SELECT t.user_name, t.artist_name, t.plays
            FROM test_counts t
            JOIN meaningful_artists a USING (artist_name)
            """
        ).df()
    finally:
        con.close()

    if train_df.empty or test_df.empty:
        raise ValueError("Temporal split produced an empty train or test set.")

    user_names = sorted(set(train_df.user_name) | set(test_df.user_name))
    artist_names = sorted(set(train_df.artist_name) | set(test_df.artist_name))
    user_index = {name: i for i, name in enumerate(user_names)}
    artist_index = {name: i for i, name in enumerate(artist_names)}

    def matrix(df):
        rows = df.user_name.map(user_index).to_numpy()
        cols = df.artist_name.map(artist_index).to_numpy()
        values = df.plays.astype(float).to_numpy()
        return sparse.csr_matrix(
            (values, (rows, cols)),
            shape=(len(user_names), len(artist_names)),
        )

    train_matrix = matrix(train_df)
    test_matrix = matrix(test_df)

    # Drop users whose entire train history was pruned by the artist threshold.
    keep = np.asarray(train_matrix.getnnz(axis=1) > 0).ravel()
    train_matrix = train_matrix[keep]
    test_matrix = test_matrix[keep]
    user_names = [name for name, keep_user in zip(user_names, keep) if keep_user]

    return train_matrix, test_matrix, user_names, artist_names


def precision_recall_ndcg_map(hits: list[int], n_relevant: int, k: int) -> dict:
    """Ranking metrics for a single user given a binary hit list."""
    hits = hits[:k]
    seen = sum(hits)
    precision = seen / k if k else 0.0
    recall = seen / n_relevant if n_relevant else 0.0

    dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
    ideal_hits = min(n_relevant, k)
    idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
    ndcg = dcg / idcg if idcg else 0.0

    hits_so_far = 0
    average_precision = 0.0
    for rank, hit in enumerate(hits, start=1):
        if hit:
            hits_so_far += 1
            average_precision += hits_so_far / rank
    average_precision = average_precision / n_relevant if n_relevant else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "ndcg": ndcg,
        "map": average_precision,
    }


def _recommend_ids(model, train_row, k: int) -> np.ndarray:
    ids, _ = model.recommend(
        0,
        train_row,
        N=k,
        recalculate_user=True,
        filter_already_liked_items=True,
    )
    return np.asarray(ids)


def evaluate_variant(
    model,
    train,
    test,
    artist_names: list[str],
    k: int,
    exponent: float,
    metadata: dict,
    norm_pcts: np.ndarray,
    raw_norms: np.ndarray,
) -> dict:
    """Evaluate one norm-damping exponent with fold-in inference."""
    variant = copy.copy(model)
    variant.item_factors = model.item_factors.copy()
    variant._YtY = None
    apply_norm_damping(variant, exponent)

    totals = {"precision": 0.0, "recall": 0.0, "ndcg": 0.0, "map": 0.0}
    users = train.shape[0]
    recommended_items: set[int] = set()
    recommendation_count = 0
    norm_pct_sum = 0.0
    top_norm_count = 0
    norm_explained = 0
    cosine_sum = 0.0
    content_mix: dict[str, int] = {}
    item_play_counts = np.asarray(train.sum(axis=0)).ravel()
    total_plays = float(item_play_counts.sum()) or 1.0

    for user_idx in range(users):
        train_row = train[user_idx]
        relevant = set(test[user_idx].indices.tolist())
        if not relevant:
            continue
        rec_ids = _recommend_ids(variant, train_row, k)
        hits = [1 if int(item) in relevant else 0 for item in rec_ids]
        metrics = precision_recall_ndcg_map(hits, len(relevant), k)
        for key in totals:
            totals[key] += metrics[key]

        # Fold-in vector for the diagnostic cosine.  It is computed against the
        # damped factors, matching what the endpoint actually ranks with.
        user_vector = variant.recalculate_user(0, train_row)
        user_norm = float(np.linalg.norm(user_vector)) or 1e-9

        for item in rec_ids:
            item = int(item)
            recommended_items.add(item)
            recommendation_count += 1
            norm_pct_sum += float(norm_pcts[item])
            if norm_pcts[item] >= 99.9:
                top_norm_count += 1
            if raw_norms[item] > 0:
                cos = float(
                    np.dot(variant.item_factors[item], user_vector)
                    / (np.linalg.norm(variant.item_factors[item]) * user_norm + 1e-9)
                )
            else:
                cos = 0.0
            cosine_sum += cos
            if norm_pcts[item] >= 99.0 and cos < 0.25:
                norm_explained += 1
            content_type = metadata.get(artist_names[item], {}).get("content_type", "unknown")
            content_mix[content_type] = content_mix.get(content_type, 0) + 1

    n = max(users, 1)
    novelty = 0.0
    for item in recommended_items:
        p = float(item_play_counts[item]) / total_plays
        novelty += -math.log2(max(p, 1.0 / total_plays))

    return {
        "norm_exponent": exponent,
        "users_evaluated": users,
        "precision_at_k": round(totals["precision"] / n, 6),
        "recall_at_k": round(totals["recall"] / n, 6),
        "ndcg_at_k": round(totals["ndcg"] / n, 6),
        "map_at_k": round(totals["map"] / n, 6),
        "catalog_coverage": round(len(recommended_items) / max(len(artist_names), 1), 6),
        "novelty": round(novelty / max(len(recommended_items), 1), 4),
        "mean_norm_percentile": round(norm_pct_sum / max(recommendation_count, 1), 3),
        "top_norm_share": round(top_norm_count / max(recommendation_count, 1), 6),
        "norm_explained_rate": round(norm_explained / max(recommendation_count, 1), 6),
        "mean_recommendation_cosine": round(cosine_sum / max(recommendation_count, 1), 4),
        "content_type_mix": dict(sorted(content_mix.items(), key=lambda kv: kv[1], reverse=True)),
    }


def popularity_baseline(train, test, k: int, artist_names: list[str]) -> dict:
    """Global popularity ranking with already-played items filtered out."""
    item_counts = np.asarray(train.sum(axis=0)).ravel()
    candidate_count = max(k * 20, 200)
    popular = np.argsort(-item_counts)[:candidate_count]
    totals = {"precision": 0.0, "recall": 0.0, "ndcg": 0.0, "map": 0.0}
    users = train.shape[0]

    for user_idx in range(users):
        relevant = set(test[user_idx].indices.tolist())
        if not relevant:
            continue
        played = set(train[user_idx].indices.tolist())
        rec_ids: list[int] = []
        for item in popular:
            item = int(item)
            if item not in played:
                rec_ids.append(item)
            if len(rec_ids) >= k:
                break
        if len(rec_ids) < k:
            for item in np.argsort(-item_counts)[candidate_count:]:
                item = int(item)
                if item not in played:
                    rec_ids.append(item)
                if len(rec_ids) >= k:
                    break
        hits = [1 if item in relevant else 0 for item in rec_ids]
        metrics = precision_recall_ndcg_map(hits, len(relevant), k)
        for key in totals:
            totals[key] += metrics[key]

    n = max(users, 1)
    return {
        "users_evaluated": users,
        "precision_at_k": round(totals["precision"] / n, 6),
        "recall_at_k": round(totals["recall"] / n, 6),
        "ndcg_at_k": round(totals["ndcg"] / n, 6),
        "map_at_k": round(totals["map"] / n, 6),
    }


def _markdown_report(report: dict) -> str:
    lines = [
        "# Recommender Evaluation",
        "",
        f"- Dataset: `{report['dataset']['path']}`",
        f"- Rows/users/artists: {report['dataset']['rows']:,} / "
        f"{report['dataset']['users']:,} / {report['dataset']['artists']:,}",
        f"- Evaluation sample: {report['dataset']['sample_users']:,} users",
        f"- Train/test fraction: {1 - report['dataset']['test_fraction']:.0%} / "
        f"{report['dataset']['test_fraction']:.0%}",
        f"- K: {report['k']}",
        f"- Count transform: `{report['count_transform']}`",
        f"- Manifest check: `{report['manifest_check']['status']}`",
        "",
        "| Variant | P@K | R@K | NDCG@K | MAP@K | Coverage | Novelty | Mean norm pct | Top-norm share | Norm-explained |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    base = report["baseline_popularity"]
    lines.append(
        f"| popularity | {base['precision_at_k']:.4f} | {base['recall_at_k']:.4f} | "
        f"{base['ndcg_at_k']:.4f} | {base['map_at_k']:.4f} | - | - | - | - | - |"
    )
    for variant in report["variants"]:
        lines.append(
            f"| p={variant['norm_exponent']} | {variant['precision_at_k']:.4f} | "
            f"{variant['recall_at_k']:.4f} | {variant['ndcg_at_k']:.4f} | "
            f"{variant['map_at_k']:.4f} | {variant['catalog_coverage']:.3%} | "
            f"{variant['novelty']:.2f} | {variant['mean_norm_percentile']:.2f} | "
            f"{variant['top_norm_share']:.3%} | {variant['norm_explained_rate']:.3%} |"
        )
    lines += [
        "",
        "`top_norm_share` is the share of recommendations in the top 0.1% of item",
        "norms. `norm_explained` flags a recommendation with a norm percentile",
        ">= 99 and a cosine to the folded-in profile < 0.25: the item ranks highly",
        "because of its vector magnitude, not because it matches the listener.",
        "",
    ]
    return "\n".join(lines)


def verify_manifest(
    parquet_path: Path,
    manifest_path: Path | None,
    model_dir: Path | None,
    require_match: bool,
) -> dict:
    """Verify that the parquet and model mappings belong to the same training run."""
    if manifest_path is None:
        return {"status": "not_checked"}
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        status = {"status": "missing", "path": str(manifest_path)}
        if require_match:
            raise FileNotFoundError(f"Run manifest not found: {manifest_path}")
        logger.warning("Run manifest not found at %s; skipping reproducibility check.", manifest_path)
        return status

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    expected = manifest.get("parquet", {}).get("sha256")
    actual = sha256_file(parquet_path)
    parquet_match = bool(expected and expected == actual)
    status = {
        "status": "match" if parquet_match else "mismatch",
        "manifest": str(manifest_path),
        "expected_sha256": expected,
        "actual_sha256": actual,
        "git_sha": manifest.get("git_sha"),
    }
    if not parquet_match:
        message = (
            f"Parquet hash does not match the training manifest ({parquet_path}). "
            "The evaluation would not describe the live model."
        )
        if require_match:
            raise ValueError(message)
        logger.warning(message)
        return status

    if model_dir:
        mappings_path = Path(model_dir) / "mappings.pkl"
        if mappings_path.exists():
            with open(mappings_path, "rb") as f:
                mappings = pickle.load(f)
            manifest_users = manifest.get("parquet", {}).get("users")
            manifest_artists = manifest.get("parquet", {}).get("artists")
            actual_users = len(mappings.get("user_cat", []))
            actual_artists = len(mappings.get("artist_cat", []))
            mappings_match = (
                manifest_users == actual_users and manifest_artists == actual_artists
            )
            status["model_mappings"] = {
                "expected_users": manifest_users,
                "actual_users": actual_users,
                "expected_artists": manifest_artists,
                "actual_artists": actual_artists,
                "match": mappings_match,
            }
            if not mappings_match:
                status["status"] = "model_mismatch"
                message = (
                    "Model mappings do not match the manifest dataset counts: "
                    f"users {actual_users} vs {manifest_users}, "
                    f"artists {actual_artists} vs {manifest_artists}."
                )
                if require_match:
                    raise ValueError(message)
                logger.warning(message)
        else:
            status["model_mappings"] = {"status": "missing", "path": str(mappings_path)}
            if require_match:
                raise FileNotFoundError(f"Model mappings not found: {mappings_path}")

    return status


def run_evaluation(args) -> dict:
    parquet_path = Path(args.parquet)
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet not found: {parquet_path}")

    manifest_status = verify_manifest(
        parquet_path,
        Path(args.manifest) if args.manifest else None,
        Path(args.model_dir) if args.model_dir else None,
        require_match=args.require_manifest_match,
    )

    start = time.time()
    train, test, user_names, artist_names = temporal_split(
        parquet_path,
        sample_users=args.sample_users,
        test_fraction=args.test_fraction,
        min_user_plays=args.min_user_plays,
        min_artist_plays=args.min_artist_plays,
        seed=args.seed,
    )
    logger.info("Temporal split: %d users, %d artists, train nnz=%d, test nnz=%d",
                len(user_names), len(artist_names), train.nnz, test.nnz)

    # Apply the optional play-count transform to the training matrix only.
    if args.count_transform != "raw":
        train = _apply_matrix_transform(train, args.count_transform)

    model = AlternatingLeastSquares(
        factors=args.factors,
        regularization=args.regularization,
        iterations=args.iterations,
        random_state=args.random_state,
    )
    model.fit(train, show_progress=False)

    metadata = load_artist_metadata(args.metadata)
    raw_factors = model.item_factors.copy()
    raw_norms = item_norms(raw_factors)
    norm_pcts = norm_percentiles(raw_norms)

    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": {
            "path": str(parquet_path),
            "rows": int((train + test).nnz),
            "users": len(user_names),
            "artists": len(artist_names),
            "sample_users": len(user_names),
            "test_fraction": args.test_fraction,
        },
        "k": args.k,
        "count_transform": args.count_transform,
        "manifest_check": manifest_status,
        "model": {
            "factors": args.factors,
            "iterations": args.iterations,
            "regularization": args.regularization,
            "random_state": args.random_state,
        },
        "baseline_popularity": popularity_baseline(train, test, args.k, artist_names),
        "variants": [],
        "elapsed_seconds": 0,
    }

    for exponent in args.p_values:
        variant_report = evaluate_variant(
            model, train, test, artist_names, args.k,
            exponent, metadata, norm_pcts, raw_norms,
        )
        report["variants"].append(variant_report)
        logger.info("p=%.2f NDCG@%d=%.4f norm-explained=%.2f%%",
                    exponent, args.k, variant_report["ndcg_at_k"],
                    variant_report["norm_explained_rate"] * 100)

    report["elapsed_seconds"] = round(time.time() - start, 2)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    json_path = output_dir / f"evaluation-{stamp}.json"
    md_path = output_dir / f"evaluation-{stamp}.md"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(_markdown_report(report))
    logger.info("Wrote evaluation report to %s and %s", json_path, md_path)
    return report


def _apply_matrix_transform(matrix: sparse.csr_matrix, transform: str) -> sparse.csr_matrix:
    """Apply the count transform to the non-zero entries of a CSR matrix."""
    transformed = matrix.copy()
    if transform == "cap20":
        transformed.data = np.minimum(transformed.data, 20.0)
    elif transform == "sqrt":
        transformed.data = np.sqrt(transformed.data)
    elif transform == "log1p":
        transformed.data = np.log1p(transformed.data)
    else:
        raise ValueError(f"Unknown count transform: {transform}")
    return transformed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Temporal offline evaluation for the artist recommender")
    parser.add_argument("--parquet", default="data/processed/all_listens.parquet")
    parser.add_argument("--metadata", default="models/artist_metadata.pkl")
    parser.add_argument("--manifest", default=None, help="Optional run_manifest.json to verify against")
    parser.add_argument("--model-dir", default=None, help="Model directory for mappings.pkl verification")
    parser.add_argument("--require-manifest-match", action="store_true")
    parser.add_argument("--output-dir", default="data/reports")
    parser.add_argument("--sample-users", type=int, default=EVAL_SAMPLE_USERS)
    parser.add_argument("--test-fraction", type=float, default=EVAL_TEST_FRACTION)
    parser.add_argument("--min-user-plays", type=int, default=MIN_USER_PLAYS)
    parser.add_argument("--min-artist-plays", type=int, default=MIN_ARTIST_PLAYS)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--p-values", type=float, nargs="+", default=list(EVAL_P_VALUES))
    parser.add_argument("--count-transform", default="raw", choices=["raw", "cap20", "sqrt", "log1p"])
    parser.add_argument("--factors", type=int, default=ALS_FACTORS)
    parser.add_argument("--iterations", type=int, default=ALS_ITERATIONS)
    parser.add_argument("--regularization", type=float, default=ALS_REGULARIZATION)
    parser.add_argument("--random-state", type=int, default=ALS_RANDOM_STATE)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args(argv)
    run_evaluation(args)


if __name__ == "__main__":
    main()
