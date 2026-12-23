"""Tests for the streamlined two-command jobsrec CLI."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
from click.testing import CliRunner

from jobsrec.cli import main


def _make_bronze_db(path: Path, n_rows: int = 4) -> None:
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
    con.execute("insert into crawl_runs(id, started_at) values (1, '2026-04-01 08:00:00')")
    company = (
        "{'denominacion': 'Empresa CL', 'ciudad': 'Santiago', "
        "'provincia': 'Region Metropolitana', 'industria': 'Tech', 'confidencial': False}"
    )
    con.executemany(
        "insert into jobs(id, title, company, location, description, status) values (?, ?, ?, ?, ?, ?)",
        [
            (
                f"job-{i}",
                "Desarrollador de Software",
                company,
                None,
                f"<p>Experiencia en Python y SQL #{i}.</p>",
                "active",
            )
            for i in range(n_rows)
        ],
    )
    con.executemany(
        "insert into job_observations(job_id, crawl_id, seen_at) values (?, ?, ?)",
        [(f"job-{i}", 1, "2026-04-01 09:00:00") for i in range(n_rows)],
    )
    con.commit()
    con.close()


def test_cli_exposes_only_two_commands() -> None:
    assert set(main.commands.keys()) == {"build-silver", "build-gold-contract"}


def test_cli_build_silver_and_gold_contract_all_rows_by_default(tmp_path: Path) -> None:
    db_path = tmp_path / "jobs.db"
    silver_dir = tmp_path / "silver"
    gold_dir = tmp_path / "gold"
    _make_bronze_db(db_path, n_rows=600)

    runner = CliRunner()

    res_silver = runner.invoke(
        main,
        ["build-silver", "--input-db", str(db_path), "--output-dir", str(silver_dir)],
    )
    assert res_silver.exit_code == 0, res_silver.output
    silver_payload = json.loads(res_silver.output)
    assert silver_payload["input_rows"] == 600
    assert silver_payload["output_rows"] == 600
    assert (silver_dir / "jobs.parquet").exists()

    # Default build-gold-contract must process ALL 600 rows (no 500-row cap)
    res_gold = runner.invoke(
        main,
        [
            "build-gold-contract",
            "--silver-path",
            str(silver_dir / "jobs.parquet"),
            "--output-dir",
            str(gold_dir),
        ],
    )
    assert res_gold.exit_code == 0, res_gold.output
    gold_payload = json.loads(res_gold.output)
    assert gold_payload["row_count"] == 600

    corpus = pd.read_parquet(gold_dir / "retrieval_corpus.parquet")
    assert len(corpus) == 600


def test_cli_build_gold_contract_respects_max_rows_and_short_aliases(tmp_path: Path) -> None:
    db_path = tmp_path / "jobs.db"
    silver_dir = tmp_path / "silver"
    gold_dir = tmp_path / "gold_capped"
    _make_bronze_db(db_path, n_rows=10)

    runner = CliRunner()
    assert (
        runner.invoke(
            main,
            ["build-silver", "--input-db", str(db_path), "--output-dir", str(silver_dir)],
        ).exit_code
        == 0
    )

    res = runner.invoke(
        main,
        [
            "build-gold-contract",
            "--silver",
            str(silver_dir / "jobs.parquet"),
            "--out",
            str(gold_dir),
            "--max-rows",
            "3",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["row_count"] == 3
    assert len(pd.read_parquet(gold_dir / "retrieval_corpus.parquet")) == 3


def test_cli_build_gold_contract_rejects_negative_max_rows(tmp_path: Path) -> None:
    silver = tmp_path / "silver.parquet"
    pd.DataFrame(columns=["job_id", "title", "description_text", "skills_text"]).to_parquet(
        silver, index=False
    )

    runner = CliRunner()
    res = runner.invoke(
        main,
        [
            "build-gold-contract",
            "--silver",
            str(silver),
            "--out",
            str(tmp_path / "gold"),
            "--max-rows",
            "-1",
        ],
    )
    assert res.exit_code != 0
    assert "not in the range" in res.output
