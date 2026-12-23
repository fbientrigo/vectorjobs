# vectorjobs (`jobsrec`)

Lightweight data bridge that converts the Apolo Chilean job-postings scraper
SQLite database (`data/bronze/jobs.db`) into a reproducible **silver Parquet**
table and the **JobMarketGold v0** RAG contract consumed downstream by Apolo.

## Architecture

```text
vectorjobs/
├── docs/specs/01_data_contract.md     # Bronze SQLite & Silver Parquet schema
├── outputs/golden/apolo_mvp/          # Golden snapshot artifacts for Apolo MVP
├── src/jobsrec/
│   ├── cli.py                         # 2-command CLI: build-silver, build-gold-contract
│   ├── data/
│   │   ├── schema.py                  # Column-level contract definitions & validators
│   │   └── load.py                    # Bronze SQLite -> Silver Parquet + manifest
│   ├── text/
│   │   └── job_card.py                # Deterministic job_card_text builder
│   ├── extract/
│   │   └── skills.py                  # Regex hard-skill detector (Spanish/Chilean postings)
│   └── ingest/
│       └── gold_contract.py           # Silver Parquet -> JobMarketGold v0 4-file contract
└── tests/                             # Fast synthetic unit & end-to-end tests
```

## Quick start

```bash
pip install -e ".[dev]"

# 1. Build silver Parquet from scraper SQLite DB
python -m jobsrec.cli build-silver \
    --input-db   data/bronze/jobs.db \
    --output-dir data/silver

# 2. Build JobMarketGold v0 contract (processes all rows by default)
python -m jobsrec.cli build-gold-contract \
    --silver-path data/silver/jobs.parquet \
    --output-dir  data/gold_contract/job_market_gold_v0

# Optional: deterministic row cap for quick smoke runs
python -m jobsrec.cli build-gold-contract \
    --silver-path data/silver/jobs.parquet \
    --output-dir  data/gold_contract/job_market_gold_v0 \
    --max-rows    500
```

### JobMarketGold v0 outputs

`build-gold-contract` writes four files into the target directory:

- `retrieval_corpus.parquet` — one chunk per posting with `metadata_json`
- `skill_share_by_period.parquet` — skill prevalence per `YYYY-MM` period (`confidence="low"`)
- `role_families.json` — deterministic Spanish-first keyword grouping of titles
- `dataset_manifest.json` — provenance metadata and artifact list

## Data contract & testing

See [`docs/specs/01_data_contract.md`](docs/specs/01_data_contract.md) for the
exact bronze and silver column contracts.

```bash
pytest -v
```

All tests use small synthetic fixtures and require no external database, GPU,
or network access.
