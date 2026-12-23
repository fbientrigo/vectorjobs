"""Synthetic-data tests for the JobMarketGold v0 producer."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from jobsrec.data.load import build_silver
from jobsrec.ingest.gold_contract import (
    RETRIEVAL_CORPUS_COLUMNS,
    SKILL_SHARE_COLUMNS,
    _parse_period_value,
    build_gold_contract,
)


def _synthetic_silver() -> pd.DataFrame:
    # 2024-01 in Unix-ms; one row left without a time / url to exercise fallbacks.
    # Titles/descriptions are Spanish: role_family keywords match real Chilean
    # postings (see docs/specs/01_data_contract.md), not English LinkedIn text.
    jan_2024_ms = 1704067200000
    return pd.DataFrame(
        [
            {
                "job_id": 1,
                "title": "Ingeniero Civil de Obras",
                "description": "Diseno de puentes usando AutoCAD.",
                "skills_text": "",  # bronze has no skills table -> regex fallback
                "job_card_text": "Title: Ingeniero Civil de Obras\nDescription: Diseno de puentes.",
                "application_url": "https://example.com/1",
                "location": "",
                "company_region": "Region Metropolitana",
                "formatted_work_type": "Full-time",
                "formatted_experience_level": "Mid-Senior level",
                "listed_time": jan_2024_ms,
            },
            {
                "job_id": 2,
                "title": "Desarrollador de Software",
                "description": "Se requiere manejo de Python y SQL.",
                "skills_text": "",
                "job_card_text": "Title: Desarrollador de Software\nSkills: Python, SQL",
                "application_url": "https://example.com/2",
                "location": "",
                "company_region": "Region Metropolitana",
                "formatted_work_type": "Full-time",
                "formatted_experience_level": "Associate",
                "listed_time": jan_2024_ms,
            },
            {
                "job_id": 3,
                "title": "Ingeniero Industrial de Procesos",
                "description": "Gestion de operaciones en planta.",
                "skills_text": "",  # blank skills -> no skill rows
                "job_card_text": "",  # blank -> exercise builder fallback
                "application_url": None,  # missing url -> null
                "location": "",
                "company_region": "Region de Valparaiso",
                "formatted_work_type": "Full-time",
                "formatted_experience_level": "Director",
                "listed_time": None,  # missing time -> period "unknown"
            },
        ]
    )


def test_build_gold_contract_writes_full_contract(tmp_path):
    silver = tmp_path / "silver.parquet"
    _synthetic_silver().to_parquet(silver, index=False)
    out = tmp_path / "out"

    manifest = build_gold_contract(silver, out, max_rows=10)

    # 1. all four files exist
    for name in (
        "retrieval_corpus.parquet",
        "skill_share_by_period.parquet",
        "role_families.json",
        "dataset_manifest.json",
    ):
        assert (out / name).exists(), name

    # 2. retrieval corpus
    corpus = pd.read_parquet(out / "retrieval_corpus.parquet")
    assert len(corpus) >= 1
    assert list(corpus.columns) == RETRIEVAL_CORPUS_COLUMNS
    # fallback builder produced text for the blank-job_card_text row
    assert corpus["text"].str.len().gt(0).all()
    # missing url is null, not invented
    assert corpus.loc[corpus["doc_id"] == "3", "url"].isna().all()

    # 3. skill share -- skills_text is blank, so this exercises the regex
    # fallback over description_text (jobsrec.extract.skills.match_skills).
    skills = pd.read_parquet(out / "skill_share_by_period.parquet")
    assert list(skills.columns) == SKILL_SHARE_COLUMNS
    assert (skills["confidence"] == "low").all()
    assert "AutoCAD" in set(skills["skill_name"])
    assert "SQL" in set(skills["skill_name"])

    # 4. role families
    role_families = json.loads((out / "role_families.json").read_text(encoding="utf-8"))
    assert len(role_families["role_families"]) >= 1
    by_id = {f["role_family_id"]: f for f in role_families["role_families"]}
    assert by_id["civil_infrastructure"]["posting_count"] == 1
    assert by_id["computing_software"]["posting_count"] == 1
    assert by_id["industrial_management"]["posting_count"] == 1
    # location falls back to company_region since `location` is blank, like the
    # real silver dataset (location is nullable there -- see data contract).
    assert by_id["civil_infrastructure"]["locations"] == ["Region Metropolitana"]
    assert by_id["industrial_management"]["locations"] == ["Region de Valparaiso"]
    assert by_id["civil_infrastructure"]["sample_of_total_postings"] == 3

    # 5. manifest references all artifacts
    assert set(manifest["artifacts"]) == {
        "retrieval_corpus.parquet",
        "skill_share_by_period.parquet",
        "role_families.json",
        "dataset_manifest.json",
    }

    # 6. temporal confidence is low
    assert manifest["temporal_confidence"] == "low"


def _make_chilean_bronze_db(path: Path) -> None:
    con = sqlite3.connect(path)
    con.executescript(
        """
        create table jobs (
            id text primary key,
            title text,
            company text,
            location text,
            description text,
            status text
        );
        create table job_observations (
            job_id text,
            crawl_id integer,
            seen_at timestamp,
            primary key (job_id, crawl_id)
        );
        create table crawl_runs (
            id integer primary key,
            started_at timestamp
        );
        """
    )
    con.executemany(
        "insert into crawl_runs(id, started_at) values (?, ?)",
        [(1, "2026-03-20 08:00:00"), (2, "2026-04-05 08:00:00")],
    )
    company_rm = "{'denominacion': 'Empresa CL', 'ciudad': 'Santiago', 'provincia': 'Region Metropolitana', 'industria': 'Ingenieria', 'confidencial': False}"
    con.executemany(
        "insert into jobs(id, title, company, location, description, status) values (?, ?, ?, ?, ?, ?)",
        [
            ("j-1", "Ingeniero en Informática", company_rm, None, "<p>Desarrollo en Python y SQL.</p>", "active"),
            ("j-2", "Jefe de Construcción", company_rm, None, "<p>Planos en AutoCAD y obra gruesa.</p>", "active"),
            ("j-3", "Analista de Logística", company_rm, None, "<p>Control de inventario con Excel y SQL.</p>", "active"),
            ("j-4", "Jefe de Gestión de Operaciones", company_rm, None, "<p>KPIs en Power BI y Excel.</p>", "active"),
            ("j-5", "Ingeniero Civil Industrial", company_rm, None, "<p>Mejora continua con Python y Excel.</p>", "active"),
        ],
    )
    con.executemany(
        "insert into job_observations(job_id, crawl_id, seen_at) values (?, ?, ?)",
        [
            ("j-1", 1, "2026-03-20 09:00:00"),
            ("j-2", 1, "2026-03-21 10:00:00"),
            ("j-3", 2, "2026-04-05 11:00:00"),
            ("j-4", 2, "2026-04-06 12:00:00"),
            ("j-5", 2, "2026-04-07 13:00:00"),
        ],
    )
    con.commit()
    con.close()


def test_build_silver_to_gold_contract_end_to_end(tmp_path: Path) -> None:
    db_path = tmp_path / "jobs.db"
    silver_dir = tmp_path / "silver"
    gold_dir = tmp_path / "gold"
    _make_chilean_bronze_db(db_path)

    silver_result = build_silver(db_path, silver_dir)
    build_gold_contract(silver_result.output_path, gold_dir, max_rows=50)

    corpus = pd.read_parquet(gold_dir / "retrieval_corpus.parquet")
    periods = [json.loads(m)["period"] for m in corpus["metadata_json"]]
    assert "unknown" not in periods
    assert set(periods) == {"2026-03", "2026-04"}

    skills = pd.read_parquet(gold_dir / "skill_share_by_period.parquet")
    assert not skills.empty
    assert "unknown" not in set(skills["period"])
    assert set(skills["period"]) == {"2026-03", "2026-04"}

    role_families = json.loads((gold_dir / "role_families.json").read_text(encoding="utf-8"))
    by_id = {f["role_family_id"]: f for f in role_families["role_families"]}

    assert by_id["computing_software"]["posting_count"] == 1
    assert by_id["computing_software"]["representative_titles"] == ["Ingeniero en Informática"]

    assert by_id["civil_infrastructure"]["posting_count"] == 1
    assert by_id["civil_infrastructure"]["representative_titles"] == ["Jefe de Construcción"]

    assert by_id["industrial_management"]["posting_count"] == 3
    assert set(by_id["industrial_management"]["representative_titles"]) == {
        "Analista de Logística",
        "Jefe de Gestión de Operaciones",
        "Ingeniero Civil Industrial",
    }
    assert "Ingeniero Civil Industrial" not in by_id["civil_infrastructure"]["representative_titles"]


def test_gold_contract_reads_description_text_and_last_seen_at_fallback(tmp_path: Path) -> None:
    silver = tmp_path / "silver.parquet"
    pd.DataFrame(
        [
            {
                "job_id": "row-1",
                "title": "Analista de Logística",
                "description_text": "Experiencia en SQL y cadena de suministro.",
                "skills_text": "",
                "job_card_text": "",
                "location": "",
                "company_region": "Region Metropolitana",
                "first_seen_at": None,
                "last_seen_at": "2026-04-12T15:30:00Z",
            }
        ]
    ).to_parquet(silver, index=False)
    out = tmp_path / "out"

    build_gold_contract(silver, out, max_rows=10)

    corpus = pd.read_parquet(out / "retrieval_corpus.parquet")
    assert "Experiencia en SQL y cadena de suministro." in corpus.loc[0, "text"]
    metadata = json.loads(corpus.loc[0, "metadata_json"])
    assert metadata["period"] == "2026-04"


def test_gold_contract_defaults_to_all_rows_and_honors_explicit_skills(tmp_path: Path) -> None:
    silver = tmp_path / "silver.parquet"
    rows = [
        {
            "job_id": f"id-{i}",
            "title": "Desarrollador Backend",
            "description_text": "Trabajo general sin keywords.",
            "skills_text": "Rust, Go" if i == 0 else "",
            "job_card_text": f"Title: Desarrollador Backend #{i}",
            "location": "",
            "company_region": "Region Metropolitana",
            "first_seen_at": "2026-04-01T10:00:00Z",
        }
        for i in range(520)
    ]
    pd.DataFrame(rows).to_parquet(silver, index=False)
    out = tmp_path / "out"

    manifest = build_gold_contract(silver, out)
    assert manifest["row_count"] == 520

    corpus = pd.read_parquet(out / "retrieval_corpus.parquet")
    assert len(corpus) == 520
    first_meta = json.loads(corpus.loc[0, "metadata_json"])
    assert first_meta["skills"] == ["Rust", "Go"]

    skills = pd.read_parquet(out / "skill_share_by_period.parquet")
    assert set(skills["skill_name"]) == {"Rust", "Go"}
    assert (skills["posting_count"] == 520).all()


def test_gold_contract_handles_empty_silver(tmp_path: Path) -> None:
    silver = tmp_path / "empty.parquet"
    pd.DataFrame(columns=["job_id", "title", "description_text", "skills_text"]).to_parquet(
        silver, index=False
    )
    out = tmp_path / "out_empty"

    manifest = build_gold_contract(silver, out)
    assert manifest["row_count"] == 0
    assert list(pd.read_parquet(out / "retrieval_corpus.parquet").columns) == RETRIEVAL_CORPUS_COLUMNS
    assert list(pd.read_parquet(out / "skill_share_by_period.parquet").columns) == SKILL_SHARE_COLUMNS


def test_parse_period_value_rejects_bogus_numbers_and_normalizes_utc() -> None:
    assert _parse_period_value("2026") is None
    assert _parse_period_value("0") is None
    assert _parse_period_value(1704067200) is None
    assert _parse_period_value("1704067200") is None
    assert _parse_period_value(1704067200000) == "2024-01"
    assert _parse_period_value("2026-03-31T23:30:00-03:00") == "2026-04"


def test_build_gold_contract_rejects_negative_max_rows(tmp_path: Path) -> None:
    silver = tmp_path / "silver.parquet"
    _synthetic_silver().to_parquet(silver, index=False)

    with pytest.raises(ValueError, match="max_rows must be >= 0"):
        build_gold_contract(silver, tmp_path / "out", max_rows=-1)


def test_role_families_deduplicates_repeated_skills_per_posting(tmp_path: Path) -> None:
    silver = tmp_path / "silver.parquet"
    pd.DataFrame(
        [
            {
                "job_id": "1",
                "title": "Desarrollador Backend",
                "description_text": "Backend",
                "skills_text": "Python, Python, Python",
                "first_seen_at": "2026-04-01T10:00:00Z",
            },
            {
                "job_id": "2",
                "title": "Desarrollador Backend",
                "description_text": "Backend",
                "skills_text": "SQL",
                "first_seen_at": "2026-04-01T10:00:00Z",
            },
            {
                "job_id": "3",
                "title": "Desarrollador Backend",
                "description_text": "Backend",
                "skills_text": "SQL",
                "first_seen_at": "2026-04-01T10:00:00Z",
            },
        ]
    ).to_parquet(silver, index=False)
    out = tmp_path / "out"

    build_gold_contract(silver, out)
    role_families = json.loads((out / "role_families.json").read_text(encoding="utf-8"))
    by_id = {f["role_family_id"]: f for f in role_families["role_families"]}
    assert by_id["computing_software"]["skills"] == ["SQL", "Python"]

