"""Train the lead scoring model from the database and save it.

Usage:
    revpilot-train
    revpilot-train --output artifacts/lead_scoring.joblib
"""

import argparse
import json
import logging
from pathlib import Path

from revpilot.config import get_settings
from revpilot.data.tables import load_tables
from revpilot.db.session import get_engine
from revpilot.logging_config import configure_logging
from revpilot.ml.lead_scoring import train

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path, default=settings.model_path("leads", "demo"))
    args = parser.parse_args(argv)

    configure_logging(settings.log_level)
    model = train(load_tables(get_engine()))
    model.save(args.output)

    summary = {k: v for k, v in model.metrics.items() if k != "lift_by_decile"}
    logger.info("Saved model to %s\n%s", args.output, json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
