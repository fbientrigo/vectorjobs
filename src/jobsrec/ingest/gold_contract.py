"""
JobMarketGold v0 producer — builds a RAG-ready contract from silver jobs.

Reads ``data/silver/jobs.parquet`` and emits the four-file contract under
``data/gold_contract/job_market_gold_v0/``:

* ``retrieval_corpus.parquet``      — one row per sampled posting
* ``skill_share_by_period.parquet`` — skill prevalence per period (low-confidence)
* ``role_families.json``            — deterministic keyword grouping of titles
* ``dataset_manifest.json``         — provenance + artifact list

This is a sibling of ``populares.py`` (different source/schema); it does not
share that code path. Temporal coverage in silver is thin, so trend/period and
role-family signals are marked ``confidence="low"``.
"""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from jobsrec.extract.skills import match_skills

SCHEMA_VERSION = "0.0.1"
SOURCE_NAME = "apolo_scraper_cl_job_postings"  # real Chilean postings; see docs/specs/01_data_contract.md

RETRIEVAL_CORPUS_COLUMNS = [
    "chunk_id",
    "doc_id",
    "title",
    "text",
    "source_name",
    "url",
    "section_type",
    "metadata_json",
]

SKILL_SHARE_COLUMNS = [
    "period",
    "skill_name",
    "skill_share",
    "posting_count",
    "evidence_count",
    "confidence",
]

# ponytail: naive substring rules over titles; upgrade to embeddings/clustering
# if recall matters. First match wins; postings matching none are unassigned.
# Keywords are Spanish-first (diacritics stripped before matching): the
# underlying postings (data/silver/jobs.parquet) are real Chilean job-board
# listings. Order matters: industrial_management and computing_software precede
# civil_infrastructure so Chilean "Ingeniero Civil Industrial" / "Informatico"
# titles are not misclassified under civil_infrastructure.
ROLE_FAMILY_RULES: dict[str, dict[str, Any]] = {
    "industrial_management": {
        "label": "Ingenieria Industrial y Gestion",
        "keywords": [
            "civil industrial",
            "ingeniero industrial",
            "ingeniera industrial",
            "gestion de proyectos",
            "gestion de operaciones",
            "operaciones",
            "logistic",
            "supply chain",
            "procesos",
        ],
    },
    "computing_software": {
        "label": "Computacion, Software y Datos",
        "keywords": [
            "informat",
            "software",
            "programador",
            "desarrollador",
            "desarrolladora",
            "sistemas",
            "full stack",
            "backend",
            "frontend",
            "analista de datos",
        ],
    },
    "civil_infrastructure": {
        "label": "Ingenieria Civil e Infraestructura",
        "keywords": [
            "ingeniero civil",
            "ingeniera civil",
            "obra civil",
            "obras civiles",
            "construccion",
            "geotecni",
            "estructural",
        ],
    },
}


def _clean_str(value: Any) -> str:
    """Coerce a possibly-missing cell to a stripped string ('' for NaN/None)."""
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def _split_skills(skills_text: Any) -> list[str]:
    raw = _clean_str(skills_text)
    if not raw:
        return []
    return [s.strip() for s in raw.split(",") if s.strip()]


def _row_skills(row: pd.Series) -> list[str]:
    """Real skills for one posting. ``skills_text`` is always empty in this
    dataset (bronze has no skills table yet — see docs/specs/01_data_contract.md),
    so fall back to a small deterministic regex detector over the real posting
    description (jobsrec.extract.skills) rather than leaving skills empty.
    """
    explicit = _split_skills(row.get("skills_text"))
    if explicit:
        return explicit
    description = _clean_str(row.get("description_text")) or _clean_str(row.get("description"))
    _, detected = match_skills(description)
    return detected


def _row_location(row: pd.Series) -> str:
    return _clean_str(row.get("location")) or _clean_str(row.get("company_region"))


def _normalize_title(text: str) -> str:
    """Lowercase and strip diacritics so Spanish accents match ASCII keywords."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


def _parse_period_value(value: Any) -> str | None:
    """Parse an ISO timestamp string or legacy Unix-ms number into ``YYYY-MM``."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return None if pd.isna(value) else value.strftime("%Y-%m")
    if pd.api.types.is_number(value):
        if pd.isna(value):
            return None
        try:
            ts = pd.to_datetime(int(float(value)), unit="ms", utc=True)
        except (ValueError, TypeError, OverflowError):
            return None
        return None if pd.isna(ts) else ts.strftime("%Y-%m")
    text = _clean_str(value)
    if not text:
        return None
    ts = pd.to_datetime(text, utc=True, errors="coerce")
    if not pd.isna(ts):
        return ts.strftime("%Y-%m")
    try:
        ts = pd.to_datetime(int(float(text)), unit="ms", utc=True)
    except (ValueError, TypeError, OverflowError):
        return None
    return None if pd.isna(ts) else ts.strftime("%Y-%m")


def _period_for(row_or_value: Any) -> str:
    """Month string ``YYYY-MM`` from ``first_seen_at`` / ``last_seen_at`` / ``listed_time``."""
    if isinstance(row_or_value, (pd.Series, dict)):
        for col in ("first_seen_at", "last_seen_at", "listed_time"):
            period = _parse_period_value(row_or_value.get(col))
            if period is not None:
                return period
        return "unknown"
    return _parse_period_value(row_or_value) or "unknown"


def _row_text(row: pd.Series) -> str:
    """Prefer the precomputed job_card_text; fall back to the builder."""
    precomputed = _clean_str(row.get("job_card_text"))
    if precomputed:
        return precomputed
    from jobsrec.text.job_card import build_job_card_text

    return build_job_card_text(
        title=_clean_str(row.get("title")),
        description=_clean_str(row.get("description_text")) or _clean_str(row.get("description")),
        experience=_clean_str(row.get("formatted_experience_level")),
        work_type=_clean_str(row.get("formatted_work_type")),
        location=_clean_str(row.get("location")),
        skills_text=_clean_str(row.get("skills_text")),
    )


def _build_retrieval_corpus(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        doc_id = _clean_str(row.get("job_id")) or str(row.name)
        url = _clean_str(row.get("application_url"))
        metadata = {
            "location": _row_location(row),
            "work_type": _clean_str(row.get("formatted_work_type")),
            "experience": _clean_str(row.get("formatted_experience_level")),
            "skills": _row_skills(row),
            "period": _period_for(row),
        }
        rows.append(
            {
                "chunk_id": f"{doc_id}-0",
                "doc_id": doc_id,
                "title": _clean_str(row.get("title")),
                "text": _row_text(row),
                "source_name": SOURCE_NAME,
                "url": url or None,
                "section_type": "job_posting",
                "metadata_json": json.dumps(metadata, ensure_ascii=False),
            }
        )
    return pd.DataFrame(rows, columns=RETRIEVAL_CORPUS_COLUMNS)


def _build_skill_share(df: pd.DataFrame) -> pd.DataFrame:
    # postings per period, and per-(period, skill) evidence counts
    postings_per_period: Counter[str] = Counter()
    evidence: Counter[tuple[str, str]] = Counter()
    for _, row in df.iterrows():
        period = _period_for(row)
        postings_per_period[period] += 1
        for skill in set(_row_skills(row)):
            evidence[(period, skill)] += 1

    rows: list[dict[str, Any]] = []
    for (period, skill), evidence_count in sorted(evidence.items()):
        posting_count = postings_per_period[period]
        rows.append(
            {
                "period": period,
                "skill_name": skill,
                "skill_share": evidence_count / posting_count if posting_count else 0.0,
                "posting_count": posting_count,
                "evidence_count": evidence_count,
                "confidence": "low",
            }
        )
    return pd.DataFrame(rows, columns=SKILL_SHARE_COLUMNS)


def _build_role_families(df: pd.DataFrame) -> dict[str, Any]:
    # accumulate per family
    acc: dict[str, dict[str, Any]] = {
        fam_id: {
            "titles": [],
            "skills": Counter(),
            "locations": [],
            "count": 0,
        }
        for fam_id in ROLE_FAMILY_RULES
    }

    for _, row in df.iterrows():
        title = _clean_str(row.get("title"))
        title_norm = _normalize_title(title)
        for fam_id, rule in ROLE_FAMILY_RULES.items():
            if any(kw in title_norm for kw in rule["keywords"]):
                bucket = acc[fam_id]
                bucket["count"] += 1
                if title and title not in bucket["titles"]:
                    bucket["titles"].append(title)
                for skill in _row_skills(row):
                    bucket["skills"][skill] += 1
                loc = _row_location(row)
                if loc and loc not in bucket["locations"]:
                    bucket["locations"].append(loc)
                break  # first match wins

    total_postings = len(df)
    families = []
    for fam_id, rule in ROLE_FAMILY_RULES.items():
        bucket = acc[fam_id]
        skill_hits = bucket["skills"].most_common(10)
        families.append(
            {
                "role_family_id": fam_id,
                "label": rule["label"],
                "representative_titles": bucket["titles"][:5],
                "skills": [s for s, _ in skill_hits],
                "locations": bucket["locations"][:10],
                "posting_count": bucket["count"],
                # keyword-substring grouping over real postings, not a verified
                # occupation taxonomy or an employability signal.
                "confidence": "low",
                "sample_of_total_postings": total_postings,
                "skills_evidence_basis": (
                    "regex-detected hard skills from posting text"
                    if skill_hits
                    else "insufficient evidence"
                ),
            }
        )
    return {"schema_version": SCHEMA_VERSION, "role_families": families}


def build_gold_contract(
    silver_path: str | Path,
    out_dir: str | Path,
    max_rows: int = 500,
) -> dict[str, Any]:
    """Build the JobMarketGold v0 contract; returns the manifest dict."""
    df = pd.read_parquet(silver_path)
    if max_rows is not None and max_rows >= 0:
        df = df.head(max_rows)  # deterministic sample, no shuffle

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    retrieval_corpus = _build_retrieval_corpus(df)
    skill_share = _build_skill_share(df)
    role_families = _build_role_families(df)

    retrieval_corpus.to_parquet(out / "retrieval_corpus.parquet", index=False)
    skill_share.to_parquet(out / "skill_share_by_period.parquet", index=False)
    (out / "role_families.json").write_text(
        json.dumps(role_families, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    created_at = datetime.now(timezone.utc).isoformat()
    artifacts = [
        "retrieval_corpus.parquet",
        "skill_share_by_period.parquet",
        "role_families.json",
        "dataset_manifest.json",
    ]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": f"job-market-gold-v0-{created_at}",
        "source": str(silver_path),
        "created_at": created_at,
        "row_count": int(len(retrieval_corpus)),
        # ponytail: thin temporal coverage -> pinned low; upgrade path is
        # compute_temporal_audit() in jobsrec/trends/temporal.py.
        "temporal_confidence": "low",
        "build_mode": "mvp",
        "artifacts": artifacts,
    }
    (out / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest
