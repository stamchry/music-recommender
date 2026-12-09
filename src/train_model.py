import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import logging
import pickle
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import scipy.sparse as sparse
import implicit
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_user_artist_counts(input_file, threads=2):
    """
    Aggregate play counts without materialising the full listens table.

    The training parquet holds ~90M rows with several wide string columns
    (track/release names and MBIDs). Loading all of it with pandas needs more
    RAM than a GitHub-hosted runner has. DuckDB reads only the two columns we
    need and streams the GROUP BY, keeping peak memory in the hundreds of MB.
    """
    con = duckdb.connect()
    try:
        con.execute(f"SET threads={int(threads)}")
        return con.execute(
            "SELECT user_name, artist_name, COUNT(*) AS plays "
            "FROM read_parquet(?) GROUP BY user_name, artist_name",
            [str(input_file)],
        ).df()
    finally:
        con.close()

def transform_play_counts(df_counts, transform="raw"):
    """Apply an optional transform to the play-count column.

    ``raw`` keeps the historical behaviour.  ``cap20`` limits power-user
    dominance, while ``sqrt`` and ``log1p`` compress the long tail more
    aggressively.  The transform is recorded in the run manifest and is
    evaluated by ``src.evaluate``.
    """
    transform = (transform or "raw").lower()
    df = df_counts.copy()
    plays = df["plays"].astype(float)

    if transform == "raw":
        return df
    if transform == "cap20":
        df["plays"] = plays.clip(upper=20.0)
    elif transform == "sqrt":
        df["plays"] = plays.pow(0.5)
    elif transform == "log1p":
        df["plays"] = np.log1p(plays)
    else:
        raise ValueError(
            f"Unknown ALS_COUNT_TRANSFORM '{transform}'. "
            "Expected one of: raw, cap20, sqrt, log1p."
        )
    return df


def train_model(
    input_file,
    model_dir,
    factors=50,
    regularization=0.1,
    iterations=20,
    random_state=42,
    count_transform="raw",
):
    logger.info(f"Loading data from {input_file}")
    df_counts = load_user_artist_counts(input_file)
    
    if len(df_counts) == 0:
        logger.error("No data available to train the model.")
        return

    df_counts = transform_play_counts(df_counts, transform=count_transform)
    logger.info(f"Play-count transform: {count_transform}")
        
    # We will build an implicit feedback model where items are artists.
    users = df_counts['user_name'].astype('category')
    artists = df_counts['artist_name'].astype('category')
    
    user_ids = users.cat.codes
    artist_ids = artists.cat.codes
    
    df_counts['user_id'] = user_ids
    df_counts['artist_id'] = artist_ids
    
    # Create sparse matrix: rows=users, cols=artists, values=plays
    # implicit >= 0.5.0 expects a user-item matrix for training
    user_item_data = sparse.csr_matrix(
        (df_counts['plays'].astype(float), (df_counts['user_id'], df_counts['artist_id']))
    )
    
    logger.info(f"Training model with {len(users.cat.categories)} users and {len(artists.cat.categories)} items.")
    
    # Initialize ALS model
    model = implicit.als.AlternatingLeastSquares(
        factors=factors, 
        regularization=regularization, 
        iterations=iterations, 
        random_state=random_state
    )
    
    model.fit(user_item_data)
    
    # Save mappings and model
    model_dir.mkdir(parents=True, exist_ok=True)
    
    mappings = {
        'user_cat': users.cat.categories,
        'artist_cat': artists.cat.categories
    }
    with open(model_dir / "mappings.pkl", "wb") as f:
        pickle.dump(mappings, f)
        
    with open(model_dir / "als_model.pkl", "wb") as f:
        pickle.dump(model, f)
        
    logger.info("Model training complete and saved.")

def main():
    load_dotenv(override=True)
    import importlib
    from src import config as cfg
    importlib.reload(cfg)
    
    input_file = cfg.ALL_LISTENS_PARQUET
    model_dir = cfg.MODELS_DIR
    
    bucket = os.getenv("AWS_S3_BUCKET")
    if bucket:
        from src.s3_utils import download_file, upload_directory
        download_file(bucket, "data/processed/all_listens.parquet", input_file)
    
    if not input_file.exists():
        logger.error(f"Input file not found: {input_file}. Run clean_duckdb.py first.")
        return

    count_transform = os.getenv("ALS_COUNT_TRANSFORM", cfg.ALS_COUNT_TRANSFORM).strip().lower()
    score_exponent = float(os.getenv("SCORE_NORM_EXPONENT", cfg.SCORE_NORM_EXPONENT))
    build_metadata = os.getenv(
        "BUILD_ARTIST_METADATA", "1" if cfg.BUILD_ARTIST_METADATA else "0"
    ).strip().lower() in {"1", "true", "yes", "on"}
    metadata_limit = int(os.getenv("ARTIST_METADATA_LIMIT", cfg.ARTIST_METADATA_LIMIT))

    train_model(
        input_file,
        model_dir,
        factors=cfg.ALS_FACTORS,
        regularization=cfg.ALS_REGULARIZATION,
        iterations=cfg.ALS_ITERATIONS,
        random_state=cfg.ALS_RANDOM_STATE,
        count_transform=count_transform,
    )

    if not (model_dir / "als_model.pkl").exists():
        logger.error("Training did not produce a model; skipping metadata, manifest and upload.")
        return

    if build_metadata:
        try:
            from src.artist_metadata import build_artist_metadata
            build_artist_metadata(
                input_file,
                model_dir,
                model_dir / "artist_metadata.pkl",
                limit=metadata_limit,
                enrich=True,
            )
        except Exception as exc:
            logger.warning("Artist metadata build failed; continuing without it: %s", exc)

    from src.run_manifest import build_run_manifest
    build_run_manifest(
        input_file,
        model_dir,
        config={
            "als_factors": cfg.ALS_FACTORS,
            "als_regularization": cfg.ALS_REGULARIZATION,
            "als_iterations": cfg.ALS_ITERATIONS,
            "als_random_state": cfg.ALS_RANDOM_STATE,
            "als_count_transform": count_transform,
            "score_norm_exponent": score_exponent,
            "min_user_plays": cfg.MIN_USER_PLAYS,
            "min_artist_plays": cfg.MIN_ARTIST_PLAYS,
            "fetch_num_days": cfg.FETCH_NUM_DAYS,
        },
    )
    
    if bucket:
        from src.s3_utils import upload_directory
        upload_directory(model_dir, bucket, "models")

if __name__ == "__main__":
    main()
