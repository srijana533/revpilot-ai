"""Dataset registry endpoints."""

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from revpilot.api.deps import settings_dep
from revpilot.config import Settings
from revpilot.db.models import DatasetRecord
from revpilot.db.session import get_engine, get_session
from revpilot.services.assumptions import get_assumptions, get_defaults, reset_assumptions, set_assumptions

router = APIRouter(prefix="/datasets", tags=["datasets"])


def _dataset_response(record: DatasetRecord, assumptions: dict[str, Any]) -> dict[str, Any]:
    return {
        "key": record.key,
        "title": record.title,
        "kind": record.kind,
        "modules": record.modules,
        "currency": record.currency,
        "source_url": record.source_url,
        "license": record.license,
        "rows": record.rows,
        "quality_notes": record.quality_notes,
        "periods": record.periods,
        "loaded_at": record.loaded_at.isoformat() if record.loaded_at else None,
        "assumptions": {k: {"value": v, "is_estimate": True} for k, v in assumptions.items()},
    }


@router.get("/")
def list_datasets(
    session: Session = Depends(get_session),
    settings: Settings = Depends(settings_dep),
) -> list[dict[str, Any]]:
    engine: Engine = get_engine()
    records = list(session.scalars(select(DatasetRecord).order_by(DatasetRecord.key)))
    return [_dataset_response(r, get_assumptions(engine, r.key)) for r in records]


@router.get("/{key}")
def get_dataset(
    key: str,
    session: Session = Depends(get_session),
    settings: Settings = Depends(settings_dep),
) -> dict[str, Any]:
    engine: Engine = get_engine()
    record = session.get(DatasetRecord, key)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Dataset '{key}' not found")
    return _dataset_response(record, get_assumptions(engine, key))


@router.put("/{key}/assumptions")
def update_assumptions(
    key: str,
    body: dict[str, float],
    session: Session = Depends(get_session),
    settings: Settings = Depends(settings_dep),
) -> dict[str, Any]:
    engine: Engine = get_engine()
    record = session.get(DatasetRecord, key)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Dataset '{key}' not found")

    defaults = get_defaults(key)
    invalid = {k for k in body if k not in defaults}
    if invalid:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            f"Unknown assumption keys for dataset '{key}': {sorted(invalid)}. "
            f"Valid keys: {sorted(defaults)}",
        )

    set_assumptions(engine, key, body)
    return {"dataset": key, "updated": body}


@router.post("/{key}/reload")
def reload_dataset(
    key: str,
    session: Session = Depends(get_session),
    settings: Settings = Depends(settings_dep),
) -> dict[str, Any]:
    engine: Engine = get_engine()
    from revpilot.ingest.load import ingest

    try:
        ingest(engine, key, settings, download=False)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc

    record = session.get(DatasetRecord, key)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Dataset '{key}' not found after reload")
    session.refresh(record)
    return {"dataset": key, "status": "reloaded", "rows": record.rows}
