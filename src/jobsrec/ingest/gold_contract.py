"""
JobMarketGold v0 producer — builds a RAG-ready contract from silver jobs.

Reads ``data/silver/jobs.parquet`` and emits the four-file contract under
``data/gold_contract/job_market_gold_v0/``:

* ``retrieval_corpus.parquet``      — one row per posting
* ``skill_share_by_period.parquet`` — skill prevalence per period (low-confidence)
* ``role_families.json``            — deterministic keyword grouping of titles
* ``dataset_manifest.json``         — provenance + artifact list

Temporal coverage in silver is thin, so trend/period and role-family signals
are marked ``confidence="low"``.
"""

from __future__ import annotations

import json
import math
import numbers
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from jobsrec.extract.skills import match_skills
from jobsrec.text.job_card import build_job_card_text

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


@dataclass(frozen=True, slots=True)
class _PreparedRow:
    """Single-pass extracted representation of one silver job posting."""

    doc_id: str
    title: str
    text: str
    url: str | None
    location: str
    work_type: str
    experience: str
    skills: tuple[str, ...]
    period: str


def _clean_str(value: Any) -> str:
    """Coerce a possibly-missing cell to a stripped string ('' for NaN/None)."""
    if value is None or value is pd.NA or value is pd.NaT:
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


def _normalize_title(text: str) -> str:
    """Lowercase and strip diacritics so Spanish accents match ASCII keywords."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


_MIN_UNIX_MS = 10**11  # ~1973-03-03 in Unix ms; rejects years, 0, and Unix seconds


def _unix_ms_to_period(value: float) -> str | None:
    if not math.isfinite(value) or value < _MIN_UNIX_MS:
        return None
    try:
        return datetime.fromtimestamp(int(value) / 1000.0, tz=timezone.utc).strftime("%Y-%m")
    except (ValueError, TypeError, OverflowError, OSError):
        return None


def _parse_period_value(value: Any) -> str | None:
    """Parse an ISO timestamp string or legacy Unix-ms number into ``YYYY-MM``."""
    if value is None or isinstance(value, bool) or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        if pd.isna(value):
            return None
        dt = value.astimezone(timezone.utc) if value.tzinfo is not None else value
        return dt.strftime("%Y-%m")
    if isinstance(value, numbers.Real):
        if pd.isna(value):
            return None
        return _unix_ms_to_period(float(value))
    text = _clean_str(value)
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        dt = None
    if dt is not None:
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc)
        return dt.strftime("%Y-%m")
    try:
        numeric = float(text)
    except ValueError:
        numeric = None
    if numeric is not None:
        return _unix_ms_to_period(numeric)
    ts = pd.to_datetime(text, utc=True, errors="coerce")
    return None if pd.isna(ts) else ts.strftime("%Y-%m")


def _period_from_values(first_seen: Any, last_seen: Any, listed_time: Any) -> str:
    """Month string ``YYYY-MM`` from ``first_seen_at`` / ``last_seen_at`` / ``listed_time``."""
    for candidate in (first_seen, last_seen, listed_time):
        period = _parse_period_value(candidate)
        if period is not None:
            return period
    return "unknown"


def _prepare_rows(df: pd.DataFrame) -> list[_PreparedRow]:
    """Precompute cleaned fields, period, skills, and card text in a single itertuples pass."""
    col_idx = {col: idx + 1 for idx, col in enumerate(df.columns)}
    i_job_id = col_idx.get("job_id")
    i_title = col_idx.get("title")
    i_skills_text = col_idx.get("skills_text")
    i_desc_text = col_idx.get("description_text")
    i_desc = col_idx.get("description")
    i_job_card = col_idx.get("job_card_text")
    i_url = col_idx.get("application_url")
    i_location = col_idx.get("location")
    i_region = col_idx.get("company_region")
    i_work_type = col_idx.get("formatted_work_type")
    i_experience = col_idx.get("formatted_experience_level")
    i_first_seen = col_idx.get("first_seen_at")
    i_last_seen = col_idx.get("last_seen_at")
    i_listed_time = col_idx.get("listed_time")

    prepared: list[_PreparedRow] = []
    for tup in df.itertuples(index=True, name=None):
        doc_id = (_clean_str(tup[i_job_id]) if i_job_id is not None else "") or str(tup[0])
        title = _clean_str(tup[i_title]) if i_title is not None else ""
        description = (
            (_clean_str(tup[i_desc_text]) if i_desc_text is not None else "")
            or (_clean_str(tup[i_desc]) if i_desc is not None else "")
        )
        skills_raw = _clean_str(tup[i_skills_text]) if i_skills_text is not None else ""
        if skills_raw:
            skills = tuple(_split_skills(skills_raw))
        else:
            _, detected = match_skills(description)
            skills = tuple(detected)

        location_raw = _clean_str(tup[i_location]) if i_location is not None else ""
        location = location_raw or (_clean_str(tup[i_region]) if i_region is not None else "")
        work_type = _clean_str(tup[i_work_type]) if i_work_type is not None else ""
        experience = _clean_str(tup[i_experience]) if i_experience is not None else ""
        url = (_clean_str(tup[i_url]) if i_url is not None else "") or None
        period = _period_from_values(
            tup[i_first_seen] if i_first_seen is not None else None,
            tup[i_last_seen] if i_last_seen is not None else None,
            tup[i_listed_time] if i_listed_time is not None else None,
        )

        text = _clean_str(tup[i_job_card]) if i_job_card is not None else ""
        if not text:
            text = build_job_card_text(
                title=title,
                description=description,
                experience=experience,
                work_type=work_type,
                location=location_raw,
                skills_text=skills_raw,
            )

        prepared.append(
            _PreparedRow(
                doc_id=doc_id,
                title=title,
                text=text,
                url=url,
                location=location,
                work_type=work_type,
                experience=experience,
                skills=skills,
                period=period,
            )
        )
    return prepared


def _build_retrieval_corpus(prepared: Sequence[_PreparedRow]) -> pd.DataFrame:
    rows = [
        {
            "chunk_id": f"{row.doc_id}-0",
            "doc_id": row.doc_id,
            "title": row.title,
            "text": row.text,
            "source_name": SOURCE_NAME,
            "url": row.url,
            "section_type": "job_posting",
            "metadata_json": json.dumps(
                {
                    "location": row.location,
                    "work_type": row.work_type,
                    "experience": row.experience,
                    "skills": list(row.skills),
                    "period": row.period,
                },
                ensure_ascii=False,
            ),
        }
        for row in prepared
    ]
    return pd.DataFrame(rows, columns=RETRIEVAL_CORPUS_COLUMNS)


def _build_skill_share(prepared: Sequence[_PreparedRow]) -> pd.DataFrame:
    postings_per_period: Counter[str] = Counter()
    evidence: Counter[tuple[str, str]] = Counter()
    for row in prepared:
        postings_per_period[row.period] += 1
        for skill in set(row.skills):
            evidence[(row.period, skill)] += 1

    rows = [
        {
            "period": period,
            "skill_name": skill,
            "skill_share": evidence_count / postings_per_period[period]
            if postings_per_period[period]
            else 0.0,
            "posting_count": postings_per_period[period],
            "evidence_count": evidence_count,
            "confidence": "low",
        }
        for (period, skill), evidence_count in sorted(evidence.items())
    ]
    return pd.DataFrame(rows, columns=SKILL_SHARE_COLUMNS)


def _build_role_families(prepared: Sequence[_PreparedRow]) -> dict[str, Any]:
    acc: dict[str, dict[str, Any]] = {
        fam_id: {
            "titles": [],
            "skills": Counter(),
            "locations": [],
            "count": 0,
        }
        for fam_id in ROLE_FAMILY_RULES
    }

    for row in prepared:
        title_norm = _normalize_title(row.title)
        for fam_id, rule in ROLE_FAMILY_RULES.items():
            if any(kw in title_norm for kw in rule["keywords"]):
                bucket = acc[fam_id]
                bucket["count"] += 1
                if row.title and len(bucket["titles"]) < 5 and row.title not in bucket["titles"]:
                    bucket["titles"].append(row.title)
                for skill in dict.fromkeys(row.skills):
                    bucket["skills"][skill] += 1
                if (
                    row.location
                    and len(bucket["locations"]) < 10
                    and row.location not in bucket["locations"]
                ):
                    bucket["locations"].append(row.location)
                break  # first match wins

    total_postings = len(prepared)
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
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Build the JobMarketGold v0 contract; returns the manifest dict."""
    if max_rows is not None and max_rows < 0:
        raise ValueError("max_rows must be >= 0")

    df = pd.read_parquet(silver_path)
    if max_rows is not None:
        df = df.head(max_rows)  # deterministic sample, no shuffle

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    prepared = _prepare_rows(df)
    retrieval_corpus = _build_retrieval_corpus(prepared)
    skill_share = _build_skill_share(prepared)
    role_families = _build_role_families(prepared)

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
        # ponytail: thin temporal coverage -> pinned low.
        "temporal_confidence": "low",
        "build_mode": "mvp",
        "artifacts": artifacts,
    }
    (out / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest
