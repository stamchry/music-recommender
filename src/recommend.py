import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import logging
import pickle
from pathlib import Path
import scipy.sparse as sparse
import pandas as pd
from dotenv import load_dotenv

from src.config import SCORE_NORM_EXPONENT
from src.scoring import apply_norm_damping

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_model(model_dir):
    with open(model_dir / "als_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(model_dir / "mappings.pkl", "rb") as f:
        mappings = pickle.load(f)
    score_exponent = float(os.getenv("SCORE_NORM_EXPONENT", SCORE_NORM_EXPONENT))
    apply_norm_damping(model, score_exponent)
    logger.info("Applied item-norm damping (exponent=%.2f).", score_exponent)
    return model, mappings

def recommend(username, model_dir, data_dir, n_recommendations=10):
    try:
        model, mappings = load_model(model_dir)
    except FileNotFoundError:
        logger.error("Model files not found. Run train_model.py first.")
        return
        
    user_cat = mappings['user_cat']
    artist_cat = mappings['artist_cat']
    
    if username not in user_cat:
        logger.error(f"User {username} not found in training data.")
        return
        
    user_id = user_cat.get_loc(username)
    
    input_file = data_dir / "all_listens.parquet"
    if not input_file.exists():
        logger.error(f"Processed data file not found: {input_file}")
        return
        
    df = pd.read_parquet(input_file)
    user_df = df[df['user_name'] == username]
    df_counts = user_df.groupby(['artist_name']).size().reset_index(name='plays')
    
    df_counts = df_counts[df_counts['artist_name'].isin(artist_cat)]
    df_counts['artist_id'] = df_counts['artist_name'].apply(lambda x: artist_cat.get_loc(x))
    
    user_items = sparse.csr_matrix(
        (df_counts['plays'].astype(float), ([0] * len(df_counts), df_counts['artist_id'])),
        shape=(1, len(artist_cat))
    )
    
    logger.info(f"Generating top {n_recommendations} recommendations for {username}...")
    
    # Fold the user vector in against the damped item factors so the CLI uses
    # the same scoring path as the Lambda endpoint.
    ids, scores = model.recommend(
        0,
        user_items,
        N=n_recommendations,
        recalculate_user=True,
        filter_already_liked_items=True
    )
    
    print(f"\nTop {n_recommendations} Recommendations for {username}:")
    print("-" * 40)
    for i, (artist_id, score) in enumerate(zip(ids, scores)):
        artist_name = artist_cat[artist_id]
        print(f"{i+1}. {artist_name} (Score: {score:.4f})")
    print("-" * 40)

def main():
    load_dotenv(override=True)
    from src.config import MODELS_DIR, DATA_PROCESSED
    
    username = os.getenv("LISTENBRAINZ_USERNAME")
    
    if not username:
        logger.error("LISTENBRAINZ_USERNAME not found in environment.")
        return
        
    model_dir = MODELS_DIR
    data_dir = DATA_PROCESSED
    
    bucket = os.getenv("AWS_S3_BUCKET")
    if bucket:
        from src.s3_utils import download_directory, download_file
        download_directory(bucket, "models", model_dir)
        download_file(bucket, "data/processed/all_listens.parquet", data_dir / "all_listens.parquet")
        
    recommend(username, model_dir, data_dir)

if __name__ == "__main__":
    main()
