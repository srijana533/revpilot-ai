"""Load synthetic data into the database and optionally export it as CSV.

Usage:
    revpilot-seed                  # seed an empty database with 5,000 leads
    revpilot-seed --reset          # replace existing demo rows only
    revpilot-seed --csv-dir data/generated --leads 10000 --seed 7
"""

import argparse
import logging
from datetime import date
from pathlib import Path

from sqlalchemy import Engine, delete, func, select, text

from revpilot.config import get_settings
from revpilot.data.synthetic import generate
from revpilot.data.tables import FunnelTables
from revpilot.db.models import (
    Base,
    Company,
    DatasetRecord,
    EntityScore,
    GTMAccountMonth,
    GTMLead,
    GTMMonthly,
    GTMSegmentMonthly,
    GTMSpend,
)
from revpilot.db.session import get_engine
from revpilot.logging_config import configure_logging

logger = logging.getLogger(__name__)


def seed_database(engine: Engine, dataset: FunnelTables, reset: bool = False) -> None:
    tables = dataset.tables()
    with engine.begin() as conn:
        existing = conn.execute(select(func.count()).select_from(Company)).scalar_one()
        if existing and not reset:
            raise RuntimeError(
                f"Database already has {existing} companies. Re-run with --reset to replace them."
            )
        if reset:
            # Only demo rows belong to this command, even in a shared database.
            for table in reversed(Base.metadata.sorted_tables):
                if table.name in tables:
                    conn.execute(delete(table))
            for model in (
                GTMLead,
                GTMAccountMonth,
                GTMMonthly,
                GTMSegmentMonthly,
                GTMSpend,
                EntityScore,
            ):
                conn.execute(delete(model).where(model.dataset == "demo"))
            conn.execute(delete(DatasetRecord).where(DatasetRecord.key == "demo"))

        for name, frame in tables.items():
            frame.to_sql(
                name, conn, if_exists="append", index=False, chunksize=1_000, method="multi"
            )
            logger.info("Inserted %s rows into %s", len(frame), name)

        # Explicit ids bypass Postgres sequences; move them past the max id so that
        # rows inserted later by the app don't collide.
        if engine.dialect.name == "postgresql":
            for name in tables:
                conn.execute(
                    text(
                        f"SELECT setval(pg_get_serial_sequence('{name}', 'id'), "
                        f"COALESCE((SELECT MAX(id) FROM {name}), 1))"
                    )
                )


def export_csv(dataset: FunnelTables, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in dataset.tables().items():
        frame.to_csv(directory / f"{name}.csv", index=False)
    logger.info("Wrote CSV files to %s", directory)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--leads", type=int, default=5_000, help="number of leads (one company each)"
    )
    parser.add_argument("--months", type=int, default=24, help="length of history in months")
    parser.add_argument("--end-date", type=date.fromisoformat, default=date(2025, 12, 31))
    parser.add_argument("--seed", type=int, default=42, help="random seed for reproducibility")
    parser.add_argument("--reset", action="store_true", help="replace existing demo rows")
    parser.add_argument("--csv-dir", type=Path, help="also export the tables as CSV here")
    parser.add_argument("--no-db", action="store_true", help="skip the database (CSV export only)")
    args = parser.parse_args(argv)

    configure_logging(get_settings().log_level)
    dataset = generate(
        n_leads=args.leads, months=args.months, end_date=args.end_date, seed=args.seed
    )
    logger.info(
        "Generated %s leads, %s subscriptions, %s spend rows",
        len(dataset.leads),
        len(dataset.subscriptions),
        len(dataset.marketing_spend),
    )

    if args.csv_dir:
        export_csv(dataset, args.csv_dir)
    if not args.no_db:
        seed_database(get_engine(), dataset, reset=args.reset)
        logger.info("Database seeded")


if __name__ == "__main__":
    main()
