"""Make a fresh deployment usable: ingest datasets and train models. Safe to run on every start.

Usage:
    revpilot-bootstrap
"""

import logging

from revpilot.config import get_settings
from revpilot.db.session import get_engine
from revpilot.logging_config import configure_logging

logger = logging.getLogger(__name__)


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    engine = get_engine()

    from revpilot.ingest.load import ingest, loaded_datasets
    from revpilot.services.models import train_all

    loaded: list[str] = []

    # Try real datasets first; failures are non-fatal
    for key in ("olist", "xeducation", "telco"):
        try:
            ingest(engine, key, settings, download=True)
            loaded.append(key)
            logger.info("Loaded dataset: %s", key)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load %s (raw files absent or download failed): %s", key, exc)

    # Always ensure demo data is available
    try:
        ingest(engine, "demo", settings, download=False)
        loaded.append("demo")
        logger.info("Demo data loaded")
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to load demo data: %s", exc)

    if not loaded:
        logger.warning("No datasets loaded; the application will start with an empty database")
        return

    train_all(engine, settings, loaded)


if __name__ == "__main__":
    main()
