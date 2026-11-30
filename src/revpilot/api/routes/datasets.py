"""Dataset registry, provenance and editable assumptions."""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import Engine, select

from revpilot.api.deps import ai_rate_limit_dep, engine_dep, settings_dep
from revpilot.config import Settings
from revpilot.db.models import DatasetRecord
from revpilot.ingest.catalog import DATASETS
from revpilot.services.assumptions import describe, reset_assumptions, set_assumptions

router = APIRouter(prefix="/datasets", tags=["datasets"])


def _record(engine: Engine, key: str) -> DatasetRecord:
    with engine.connect() as conn:
        row = (
            conn.execute(select(DatasetRecord.__table__).where(DatasetRecord.key == key))
            .mappings()
            .first()
        )
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Dataset '{key}' is not loaded")
    return DatasetRecord(**row)


def _response(engine: Engine, record: DatasetRecord) -> dict[str, Any]:
    info = DATASETS.get(record.key)
    return {
        "key": record.key,
        "title": record.title,
        "kind": record.kind,
        "modules": record.modules,
        "currency": record.currency,
        "description": info.description if info else "",
        "labels": info.labels if info else {},
        "source_url": record.source_url,
        "license": record.license,
        "rows": record.rows,
        "quality_notes": record.quality_notes,
        "periods": record.periods,
        "loaded_at": record.loaded_at.isoformat() if record.loaded_at else None,
        "assumptions": describe(engine, record.key),
    }


@router.get("")
def list_datasets(engine: Engine = Depends(engine_dep)) -> list[dict[str, Any]]:
    """Loaded datasets, real ones first."""
    with engine.connect() as conn:
        keys = list(conn.execute(select(DatasetRecord.key)).scalars())
    records = [_record(engine, k) for k in keys]
    records.sort(key=lambda r: (r.kind != "real", r.key))
    return [_response(engine, r) for r in records]


@router.get("/{key}")
def get_dataset(key: str, engine: Engine = Depends(engine_dep)) -> dict[str, Any]:
    return _response(engine, _record(engine, key))


@router.put("/{key}/assumptions")
def update_assumptions(
    key: str, body: dict[str, float], engine: Engine = Depends(engine_dep)
) -> dict[str, Any]:
    """Change estimation assumptions (validated against each assumption's allowed range)."""
    _record(engine, key)
    set_assumptions(engine, key, body)
    return {"dataset": key, "assumptions": describe(engine, key)}


@router.delete("/{key}/assumptions")
def restore_defaults(key: str, engine: Engine = Depends(engine_dep)) -> dict[str, Any]:
    _record(engine, key)
    reset_assumptions(engine, key)
    return {"dataset": key, "assumptions": describe(engine, key)}


@router.post("/{key}/reload", dependencies=[Depends(ai_rate_limit_dep)])
def reload_dataset(
    key: str, engine: Engine = Depends(engine_dep), settings: Settings = Depends(settings_dep)
) -> dict[str, Any]:
    """Re-ingest from the raw files and retrain the related models."""
    if key not in DATASETS:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown dataset '{key}'")
    from revpilot.ingest.load import ingest
    from revpilot.services.models import train_all

    try:
        ingest(engine, key, settings, download=False)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    train_all(engine, settings, [key])
    return _response(engine, _record(engine, key))
