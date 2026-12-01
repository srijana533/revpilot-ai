"""Publish model artifacts atomically so concurrent readers see complete files."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib


def save_model(model: object, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".joblib", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        joblib.dump(model, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
