"""Make a fresh deployment usable: seed demo data if the database is empty and train
the lead scoring model if no model file exists. Safe to run on every start.

Usage:
    revpilot-bootstrap
"""

import logging

from sqlalchemy import func, select

from revpilot.config import get_settings
from revpilot.data.seed import seed_database
from revpilot.data.synthetic import generate
from revpilot.data.tables import load_tables
from revpilot.db.models import Lead
from revpilot.db.session import get_engine
from revpilot.logging_config import configure_logging
from revpilot.ml.lead_scoring import train

logger = logging.getLogger(__name__)


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    engine = get_engine()

    with engine.connect() as conn:
        leads = conn.execute(select(func.count()).select_from(Lead)).scalar_one()
    if leads == 0:
        logger.info("Database is empty; loading demo data")
        seed_database(engine, generate())
    else:
        logger.info("Database has %s leads; skipping demo data", leads)

    if settings.lead_model_path.exists():
        logger.info("Lead scoring model found at %s", settings.lead_model_path)
    else:
        logger.info("Training lead scoring model")
        train(load_tables(engine)).save(settings.lead_model_path)


if __name__ == "__main__":
    main()
