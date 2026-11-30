"""Load datasets into the database: canonical tables, summaries, registry, then models.

revpilot-ingest                    # all real datasets (download if needed) + demo
revpilot-ingest olist telco        # specific datasets
revpilot-ingest --no-download      # only use files already in data/raw
"""

import argparse
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import Engine, delete, func, insert, select

from revpilot.config import Settings, get_settings
from revpilot.data.seed import seed_database
from revpilot.data.synthetic import generate
from revpilot.data.tables import load_tables
from revpilot.db.bulk import insert_frame
from revpilot.db.models import (
    Company,
    DatasetRecord,
    GTMAccountMonth,
    GTMLead,
    GTMMonthly,
    GTMSegmentMonthly,
    GTMSpend,
    OlistSale,
    TelcoCustomer,
    XEducationLead,
)
from revpilot.db.session import get_engine
from revpilot.ingest import demo, olist, telco, xeducation
from revpilot.ingest.canonical import FunnelData
from revpilot.ingest.catalog import DATASETS, DatasetInfo, get_dataset
from revpilot.ingest.kaggle import DownloadError, ensure_downloaded
from revpilot.logging_config import configure_logging

logger = logging.getLogger(__name__)

FUNNEL_TABLES = (GTMLead, GTMAccountMonth, GTMMonthly, GTMSegmentMonthly, GTMSpend)


def _register(
    engine: Engine,
    info: DatasetInfo,
    rows: dict[str, int],
    notes: list[str],
    periods: dict[str, object],
) -> None:
    with engine.begin() as conn:
        conn.execute(delete(DatasetRecord).where(DatasetRecord.key == info.key))
        conn.execute(
            insert(DatasetRecord).values(
                key=info.key,
                modules=list(info.modules),
                kind=info.kind,
                title=info.title,
                source_url=info.source_url,
                license=info.license,
                currency=info.currency,
                rows=rows,
                quality_notes=notes,
                periods=periods,
                loaded_at=datetime.now(UTC),
            )
        )


def _load_funnel(engine: Engine, key: str, data: FunnelData) -> dict[str, int]:
    rows: dict[str, int] = {}
    with engine.begin() as conn:
        for model in FUNNEL_TABLES:
            conn.execute(delete(model).where(model.dataset == key))
        frames: dict[Any, pd.DataFrame] = {
            GTMLead: data.leads,
            GTMAccountMonth: data.account_months,
            GTMMonthly: data.monthly,
            GTMSegmentMonthly: data.segment_monthly,
        }
        if data.spend is not None:
            frames[GTMSpend] = data.spend
        for model, frame in frames.items():
            rows[model.__tablename__] = insert_frame(
                conn, model.__table__, frame.assign(dataset=key)
            )
        if "olist_sales" in data.extra_tables:
            conn.execute(delete(OlistSale))
            rows["olist_sales"] = insert_frame(
                conn, OlistSale.__table__, data.extra_tables["olist_sales"]
            )
    return rows


def _replace(engine: Engine, model: type, frame: pd.DataFrame) -> int:
    with engine.begin() as conn:
        conn.execute(delete(model))
        return insert_frame(conn, model.__table__, frame)  # type: ignore[attr-defined]


def ingest(engine: Engine, key: str, settings: Settings, download: bool = True) -> None:
    info = get_dataset(key)
    started = time.perf_counter()
    raw = settings.raw_data_dir
    if info.kaggle and download:
        username = settings.kaggle_username
        secret = settings.kaggle_key.get_secret_value() if settings.kaggle_key else None
        ensure_downloaded(info, raw, username, secret)

    if key == "olist":
        data = olist.load(raw)
        rows = _load_funnel(engine, key, data)
        _register(engine, info, rows, data.quality_notes, data.periods)
    elif key == "xeducation":
        frame, notes = xeducation.load(raw)
        rows = {"xed_leads": _replace(engine, XEducationLead, frame)}
        _register(engine, info, rows, notes, {})
    elif key == "telco":
        frame, notes = telco.load(raw)
        rows = {"telco_customers": _replace(engine, TelcoCustomer, frame)}
        _register(engine, info, rows, notes, {})
    elif key == "demo":
        with engine.connect() as conn:
            existing = conn.execute(select(func.count()).select_from(Company)).scalar_one()
        if not existing:
            seed_database(engine, generate())
        data = demo.funnel(load_tables(engine))
        rows = _load_funnel(engine, key, data)
        rows["companies"] = existing or len(data.leads)
        _register(engine, info, rows, data.quality_notes, data.periods)
    else:  # pragma: no cover - guarded by the catalog
        raise KeyError(key)

    # Stored scores are kept until retraining replaces them in one transaction, so pages
    # never see an empty list while a dataset reloads.
    logger.info("Ingested %s in %.1fs: %s", key, time.perf_counter() - started, rows)


def loaded_datasets(engine: Engine) -> set[str]:
    with engine.connect() as conn:
        return set(conn.execute(select(DatasetRecord.key)).scalars())


def ingest_all(
    engine: Engine, settings: Settings, keys: list[str] | None = None, download: bool = True
) -> dict[str, str]:
    """Ingest datasets; a failing real dataset is reported, not fatal (demo still works)."""
    results: dict[str, str] = {}
    for key in keys or list(DATASETS):
        try:
            ingest(engine, key, settings, download=download)
            results[key] = "loaded"
        except (DownloadError, FileNotFoundError, ValueError) as exc:
            logger.error("Could not load %s: %s", key, exc)
            results[key] = f"failed: {exc}"
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("datasets", nargs="*", choices=[*DATASETS, []], help="default: all")
    parser.add_argument("--no-download", action="store_true", help="use files in data/raw only")
    parser.add_argument("--raw-dir", type=Path, help="override RAW_DATA_DIR")
    args = parser.parse_args(argv)

    settings = get_settings()
    if args.raw_dir:
        settings = settings.model_copy(update={"raw_data_dir": args.raw_dir})
    configure_logging(settings.log_level)

    from revpilot.services.models import train_all  # avoid import cycle at module load

    engine = get_engine()
    results = ingest_all(engine, settings, args.datasets or None, download=not args.no_download)
    train_all(engine, settings, [k for k, v in results.items() if v == "loaded"])
    for key, status in results.items():
        logger.info("%-11s %s", key, status)


if __name__ == "__main__":
    main()
