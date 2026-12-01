"""Make a deployment usable on first start; fast and safe on every restart.

1. Seed the synthetic demo if the database has no demo leads, and load it into the
   canonical funnel tables.
2. If INGEST_REAL_DATA is on (default), load each real dataset that isn't loaded yet
   (Olist, X Education, Telco), downloading it from Kaggle if the raw files are missing.
   Failures are logged, not fatal: the demo still works.
3. Train each model whose file is missing.

Usage:
    revpilot-bootstrap
"""

import argparse
import logging

from sqlalchemy import Engine, func, select

from revpilot.config import Settings, get_settings
from revpilot.data.seed import seed_database
from revpilot.data.synthetic import generate
from revpilot.db.models import Lead
from revpilot.db.session import get_engine
from revpilot.ingest.load import ingest, loaded_datasets
from revpilot.logging_config import configure_logging
from revpilot.services.models import train_all

logger = logging.getLogger(__name__)

REAL_DATASETS = ("olist", "xeducation", "telco")
MODEL_FILES = {
    "demo": ("leads", "demo"),
    "xeducation": ("leads", "xeducation"),
    "telco": ("churn", "telco"),
}


def bootstrap(engine: Engine, settings: Settings, *, train_models: bool = True) -> dict[str, str]:
    status: dict[str, str] = {}
    with engine.connect() as conn:
        demo_leads = conn.execute(select(func.count()).select_from(Lead)).scalar_one()
    if demo_leads == 0:
        logger.info("Seeding synthetic demo data")
        seed_database(engine, generate())

    loaded = loaded_datasets(engine)
    if "demo" not in loaded:
        ingest(engine, "demo", settings, download=False)
    status["demo"] = "loaded"

    if settings.ingest_real_data:
        for key in REAL_DATASETS:
            if key in loaded:
                status[key] = "already loaded"
                continue
            try:
                ingest(engine, key, settings, download=True)
                status[key] = "loaded"
            except Exception as exc:  # network, Kaggle or file problems must not stop the app
                logger.warning("Could not load %s (demo data still works): %s", key, exc)
                status[key] = f"failed: {exc}"
    else:
        logger.info("INGEST_REAL_DATA is off; using demo data only")

    if train_models:
        warm_models(engine, settings)
    return status


def warm_models(engine: Engine, settings: Settings) -> None:
    """Train missing artifacts for datasets that have already been bootstrapped."""
    available = loaded_datasets(engine)
    to_train = [
        key for key, (module, dataset) in MODEL_FILES.items()
        if key in available and not settings.model_path(module, dataset).exists()
    ]  # fmt: skip
    if to_train:
        logger.info("Training models for: %s", ", ".join(to_train))
        train_all(engine, settings, to_train)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-training", action="store_true")
    args = parser.parse_args()
    settings = get_settings()
    configure_logging(settings.log_level)
    result = bootstrap(get_engine(), settings, train_models=not args.skip_training)
    for key, state in result.items():
        logger.info("%-11s %s", key, state)


if __name__ == "__main__":
    main()
