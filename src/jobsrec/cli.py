"""Click CLI entry-points for the jobsrec data bridge.

Commands
--------
build-silver         Load bronze SQLite -> write silver Parquet + manifest.
build-gold-contract  Load silver Parquet -> write JobMarketGold v0 contract.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import click

from jobsrec import __version__


def _setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        stream=sys.stderr,
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@click.group()
@click.version_option(version=__version__, prog_name="jobsrec")
def main() -> None:
    """jobsrec — Apolo bronze-to-silver and JobMarketGold v0 data bridge."""


@main.command("build-silver")
@click.option(
    "--input-db",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to bronze SQLite jobs.db.",
)
@click.option(
    "--output-dir",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Destination directory for jobs.parquet and manifest.json.",
)
@click.option("--log-level", default="INFO", show_default=True)
def build_silver_cmd(
    input_db: Path,
    output_dir: Path,
    log_level: str,
) -> None:
    """Load bronze SQLite, build job_card_text, and write silver Parquet."""
    _setup_logging(log_level)

    from jobsrec.data.load import build_silver

    result = build_silver(input_db=input_db, output_dir=output_dir)
    click.echo(
        json.dumps(
            {
                "output_path": str(result.output_path),
                "manifest_path": str(result.manifest_path),
                "input_rows": result.input_rows,
                "output_rows": result.output_rows,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


@main.command("build-gold-contract")
@click.option(
    "--silver-path",
    "--silver",
    "silver_path",
    default=Path("data/silver/jobs.parquet"),
    show_default=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to the silver jobs.parquet file.",
)
@click.option(
    "--output-dir",
    "--out",
    "output_dir",
    default=Path("data/gold_contract/job_market_gold_v0"),
    show_default=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Destination directory for the JobMarketGold v0 contract.",
)
@click.option(
    "--max-rows",
    default=None,
    type=click.IntRange(min=0),
    help="Optional deterministic row cap (omit to process all rows).",
)
@click.option("--log-level", default="INFO", show_default=True)
def build_gold_contract_cmd(
    silver_path: Path,
    output_dir: Path,
    max_rows: int | None,
    log_level: str,
) -> None:
    """Build the four-file JobMarketGold v0 contract from silver Parquet."""
    _setup_logging(log_level)

    from jobsrec.ingest.gold_contract import build_gold_contract

    manifest = build_gold_contract(
        silver_path=silver_path,
        out_dir=output_dir,
        max_rows=max_rows,
    )
    click.echo(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
