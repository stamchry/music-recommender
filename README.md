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

`weekly_retrain.yml` runs on Sunday 02:00 UTC or manually. `weekly_evaluation.yml` runs after a successful retrain, downloads the exact parquet and run manifest, verifies that the dataset and model mappings belong to the same run, and publishes a temporal evaluation report to S3. `deploy_lambda.yml` builds a Python 3.11 bundle in the AWS SAM container, copies `libgomp.so.1`, and, when AWS secrets are configured, stages the ZIP in S3 and updates the Lambda function after a successful weekly run, relevant pushes, or manually. The endpoint is a regional Function URL in `us-east-1`, not API Gateway or edge compute. `pages.yml` deploys `web/` to GitHub Pages.

## Design decisions

**DuckDB instead of Pandas.** The dump window is too large for one dataframe. `src/clean_duckdb.py` stages JSON in DuckDB, normalizes names, strips edition tags, drops placeholders, deduplicates, and keeps users with at least 10 plays and artists with at least 5 plays. It writes ZSTD Parquet. `src/run_weekly_pipeline.py` processes one daily archive at a time and deletes it after staging, so disk use is roughly one archive plus the staging database. `src/train_model.py` also aggregates counts in DuckDB.

**ALS with folding-in at inference.** The model is trained once on the global user-artist matrix (`factors=50`, `regularization=0.1`, `iterations=20`). At request time, `src/lambda_function.py` builds a sparse vector from the user's top artists and calls `model.recommend(..., recalculate_user=True)`, projecting it against fixed artist factors. No per-user retraining is needed.

**Norm-damped scoring.** Raw ALS dot products reward item-factor magnitude, not just direction. A handful of power-user items (for example the German audio-drama series `Die drei ???`) can end up with vector norms far above the rest of the catalog and then dominate unrelated users' recommendations. `src/scoring.py` divides each score by `‖v_i‖ ** SCORE_NORM_EXPONENT`; the default `0.5` is evaluated in `src/evaluate.py` against `0` (raw dot product) and `1.0` (cosine). The default keeps ranking quality close to raw ALS while removing the norm-driven artifacts.

**Artist metadata sidecar.** `src/artist_metadata.py` builds `models/artist_metadata.pkl` from the training parquet. It keeps the MusicBrainz MBID, type, disambiguation, tags, and a coarse content type (`music`, `audio_drama`, `audiobook`, `spoken_word`, `unknown`) next to the name-keyed catalog. The Lambda returns this metadata with each recommendation, and the web UI shows a content badge and a MusicBrainz link. The model still keys items by name, so colliding names are reported as `ambiguous` rather than silently merged.

**Model caching in Lambda.** `MODEL_CACHE` keeps the model, mappings, original item norms, and metadata sidecar in memory across warm invocations. On cold start, the handler reads local files or downloads `models/als_model.pkl`, `models/mappings.pkl`, and `models/artist_metadata.pkl` from S3 into `/tmp`. Damping is applied once at load time; the original norms are retained for autocomplete ordering and diagnostics.

## Project structure

```text
.github/workflows/              weekly_retrain, weekly_evaluation, deploy_lambda, pages
deploy/lambda_requirements.txt  Lambda pins
src/
  run_weekly_pipeline.py        weekly orchestration
  fetch_dump.py                 dump discovery and download
  fetch_listens.py              optional API harvest
  clean_duckdb.py               DuckDB cleanup to ZSTD Parquet
  train_model.py                ALS training
  scoring.py                    item-norm damping and diagnostics
  artist_metadata.py            MusicBrainz sidecar builder/loader
  evaluate.py                   temporal offline evaluation report
  run_manifest.py               data/model reproducibility manifest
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

Run the web UI against local models with `python -m src.serve_dev` and open `http://localhost:8000`. The dev server serves `web/` and routes `/api/recommend` to `lambda_handler`. `.env.example` covers the common settings; the scripts also read optional overrides such as `LISTENBRAINZ_USERNAMES`, `FETCH_NUM_DAYS`, `ALS_*`, `MIN_*`, `SCORE_NORM_EXPONENT`, and `ALS_COUNT_TRANSFORM`.

Useful environment switches:

- `SCORE_NORM_EXPONENT` (default `0.5`): inference norm damping.
- `ALS_COUNT_TRANSFORM` (default `raw`): `raw`, `cap20`, `sqrt`, or `log1p` play-count weighting during training.
- `BUILD_ARTIST_METADATA=1`: build the MusicBrainz sidecar after training.
- `ARTIST_METADATA_LIMIT` (default `200`): number of catalog entries enriched through the MusicBrainz API per run.

## Testing

`python -m pytest` runs the pytest suite covering config, fetching, dump download, DuckDB cleanup, ALS training, scoring, metadata, evaluation helpers, CLI recommendation, the Lambda handler, S3 helpers, the dev server, and weekly orchestration.

## Evaluation

`src/evaluate.py` performs a temporal evaluation: it holds out the last 20% of the listening window, trains a temporary ALS model on the earlier portion, and folds in each sampled user exactly like the Lambda endpoint. It reports Precision@K, Recall@K, NDCG@K, MAP@K, a popularity baseline, catalog coverage, novelty, mean item-norm percentile, the share of recommendations in the top 0.1% of item norms, a “norm-explained” rate (high norm and low cosine), and the content-type mix from the metadata sidecar.

```bash
python -m src.evaluate --sample-users 2000 --p-values 0 0.25 0.5 0.75 1.0
```

The report is written to `data/reports/` as JSON and Markdown. The run manifest (`models/run_manifest.json`) records the parquet hash, row/user/artist counts, git SHA, model hyperparameters, count transform, and scoring exponent. It is written by `src/train_model.py` and uploaded with the model artifacts. `notebooks/model_evaluation.ipynb` remains a historical random-holdout notebook.

## Limitations and future work

- Artist-level recommendations only; no tracks, audio features, or demographics.
- The model still keys items by artist name. MBIDs are retained per listen and exposed as a metadata sidecar, but a full MBID re-key is future work.
- MusicBrainz type/tag enrichment is limited to the top `ARTIST_METADATA_LIMIT` most relevant catalog entries per run; other recommendations may have an MBID link but no content-type badge.
- Lambda cold starts download the model from S3; no provisioned concurrency.
- Depends on ListenBrainz dump/API availability; unknown artists are ignored.
- The demo Function URL is public and unauthenticated; the repo has no rate-limiting code.
