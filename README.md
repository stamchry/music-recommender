# Music Recommender

A music artist recommender built on public ListenBrainz data. A weekly GitHub Actions job downloads incremental dumps, cleans and deduplicates them with DuckDB, trains an implicit-feedback ALS model, and uploads the Parquet file and model artifacts to S3 when configured. A static GitHub Pages console calls a Python AWS Lambda function URL that returns top-10 artist recommendations for a ListenBrainz username or a custom artist mix.

[![Live demo](https://img.shields.io/badge/live-demo-2ea44f)](https://stamchry.github.io/music-recommender/)
[![Weekly retraining](https://github.com/stamchry/music-recommender/actions/workflows/weekly_retrain.yml/badge.svg)](https://github.com/stamchry/music-recommender/actions/workflows/weekly_retrain.yml)

## Architecture

```text
ListenBrainz dumps + API
        |
        v
GitHub Actions: weekly_retrain.yml (Sun 02:00 UTC)
  download one daily archive -> DuckDB staging -> delete raw
  normalize/dedupe/filter -> ZSTD Parquet
  train ALS -> models -> S3 (when configured)
        |
        v
GitHub Pages (static web/) -> Lambda Function URL (us-east-1)
  cold start: download model to /tmp
  warm: reuse MODEL_CACHE
  fetch ListenBrainz profile -> JSON top-10
```

`weekly_retrain.yml` runs on Sunday 02:00 UTC or manually. `deploy_lambda.yml` builds a Python 3.11 bundle in the AWS SAM container, copies `libgomp.so.1`, and, when AWS secrets are configured, stages the ZIP in S3 and updates the Lambda function after a successful weekly run, relevant pushes, or manually. The endpoint is a regional Function URL in `us-east-1`, not API Gateway or edge compute. `pages.yml` deploys `web/` to GitHub Pages.

## Design decisions

**DuckDB instead of Pandas.** The dump window is too large for one dataframe. `src/clean_duckdb.py` stages JSON in DuckDB, normalizes names, strips edition tags, drops placeholders, deduplicates, and keeps users with at least 10 plays and artists with at least 5 plays. It writes ZSTD Parquet. `src/run_weekly_pipeline.py` processes one daily archive at a time and deletes it after staging, so disk use is roughly one archive plus the staging database. `src/train_model.py` also aggregates counts in DuckDB.

**ALS with folding-in at inference.** The model is trained once on the global user-artist matrix (`factors=50`, `regularization=0.1`, `iterations=20`). At request time, `src/lambda_function.py` builds a sparse vector from the user's top artists and calls `model.recommend(..., recalculate_user=True)`, projecting it against fixed artist factors. No per-user retraining is needed.

**Model caching in Lambda.** `MODEL_CACHE` keeps the model and mappings in memory across warm invocations. On cold start, the handler reads local files or downloads `models/als_model.pkl` and `models/mappings.pkl` from S3 into `/tmp`.

## Project structure

```text
.github/workflows/              weekly_retrain, deploy_lambda, pages
deploy/lambda_requirements.txt  Lambda pins
src/
  run_weekly_pipeline.py        weekly orchestration
  fetch_dump.py                 dump discovery and download
  fetch_listens.py              optional API harvest
  clean_duckdb.py               DuckDB cleanup to ZSTD Parquet
  train_model.py                ALS training
  lambda_function.py            Lambda inference and model cache
  recommend.py                  local CLI
  serve_dev.py                  local web/API server
  s3_utils.py                   S3 helpers
  config.py                     paths and defaults
  clean_data.py                 legacy Pandas cleaner (tests only)
web/                            index.html, style.css, app.js
tests/                          pytest suite
notebooks/model_evaluation.ipynb  offline evaluation only
requirements.txt, pyproject.toml, .env.example, create_bucket.py
```

## Running locally

Use Python 3.11, the version used in CI. `data/` and `models/` are gitignored and recreated by the pipeline.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env
# edit .env: LISTENBRAINZ_USERNAME or LISTENBRAINZ_USERNAMES, optional AWS_* settings
python -m src.run_weekly_pipeline
```

`FETCH_NUM_DAYS` defaults to 7; set it to 1 for a smaller first run. Each daily archive is downloaded, unpacked, staged, and deleted before the next. In the sample data, one archive was about 220 MB compressed and 3 GB unpacked.

Run the web UI against local models with `python -m src.serve_dev` and open `http://localhost:8000`. The dev server serves `web/` and routes `/api/recommend` to `lambda_handler`. `.env.example` covers the common settings; the scripts also read optional overrides such as `LISTENBRAINZ_USERNAMES`, `FETCH_NUM_DAYS`, `ALS_*`, and `MIN_*`.

## Testing

`python -m pytest` runs 46 tests covering config, fetching, dump download, DuckDB cleanup, ALS training, CLI recommendation, the Lambda handler, S3 helpers, the dev server, and weekly orchestration.

## Evaluation

Offline evaluation is not part of the weekly pipeline. `notebooks/model_evaluation.ipynb` uses an 80/20 hold-out split and reports Precision@10 0.0846, NDCG@10 0.0691, and MAP@10 0.0434 at 40 iterations on a saved run (4,489,110 filtered plays, 62,464 artists). It has no baseline and is not run in CI.

## Limitations and future work

- Artist-level recommendations only; no tracks, audio features, or demographics.
- One offline hold-out split, no baseline, no CI evaluation.
- Lambda cold starts download the model from S3; no provisioned concurrency.
- Depends on ListenBrainz dump/API availability; unknown artists are ignored.
- The demo Function URL is public and unauthenticated; the repo has no rate-limiting code.
