"""Centralized project paths and configuration constants."""

import os
from pathlib import Path

# Project root directory (two levels up from this file if in src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_PROCESSED = DATA_DIR / "processed"
DATA_RAW_DUMP = DATA_RAW / "dump"

# Model directory
MODELS_DIR = PROJECT_ROOT / "models"

# Web directory
WEB_DIR = PROJECT_ROOT / "web"

# Default file paths
ALL_LISTENS_PARQUET = DATA_PROCESSED / "all_listens.parquet"
ALS_MODEL_FILE = MODELS_DIR / "als_model.pkl"
MAPPINGS_FILE = MODELS_DIR / "mappings.pkl"

# Model hyperparameters (overridable via environment variables)
ALS_FACTORS = int(os.getenv("ALS_FACTORS", "50"))
ALS_REGULARIZATION = float(os.getenv("ALS_REGULARIZATION", "0.1"))
ALS_ITERATIONS = int(os.getenv("ALS_ITERATIONS", "20"))
ALS_RANDOM_STATE = int(os.getenv("ALS_RANDOM_STATE", "42"))

# Training play-count transform: raw | cap20 | sqrt | log1p
ALS_COUNT_TRANSFORM = os.getenv("ALS_COUNT_TRANSFORM", "raw").strip().lower()

# Inference scoring. exponent=0 keeps the raw dot product, 1 is cosine.
# 0.5 is the default compromise found by offline evaluation; see README.
SCORE_NORM_EXPONENT = float(os.getenv("SCORE_NORM_EXPONENT", "0.5"))

# Feature selection thresholds
MIN_USER_PLAYS = int(os.getenv("MIN_USER_PLAYS", "10"))
MIN_ARTIST_PLAYS = int(os.getenv("MIN_ARTIST_PLAYS", "5"))

# Ingestion pipeline rolling window duration (in days/dumps)
FETCH_NUM_DAYS = int(os.getenv("FETCH_NUM_DAYS", "7"))

# Entity metadata sidecar
ARTIST_METADATA_FILE = MODELS_DIR / "artist_metadata.pkl"
ARTIST_METADATA_LIMIT = int(os.getenv("ARTIST_METADATA_LIMIT", "200"))
BUILD_ARTIST_METADATA = os.getenv("BUILD_ARTIST_METADATA", "0").strip().lower() in {"1", "true", "yes", "on"}

# Evaluation defaults
EVAL_TEST_FRACTION = float(os.getenv("EVAL_TEST_FRACTION", "0.2"))
EVAL_SAMPLE_USERS = int(os.getenv("EVAL_SAMPLE_USERS", "2000"))
EVAL_P_VALUES = tuple(
    float(value)
    for value in os.getenv("EVAL_P_VALUES", "0,0.25,0.5,0.75,1.0").split(",")
    if value.strip()
)

