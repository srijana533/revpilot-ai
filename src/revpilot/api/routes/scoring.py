"""Real-data scoring models: lead scoring (X Education) and churn prediction (Telco)."""

from typing import Any, Literal

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import Engine, func, select

from revpilot.api.deps import engine_dep, model_store, settings_dep
from revpilot.config import Settings
from revpilot.db.models import EntityScore
from revpilot.ml.scoring import ScoringModel, grade
from revpilot.services.models import retention_actions, risk_band

router = APIRouter(prefix="/scoring", tags=["scoring"])

Module = Literal["leads", "churn"]
DATASET_FOR = {"leads": "xeducation", "churn": "telco"}
BOOLEAN_AS_CATEGORY = {"do_not_email", "free_copy"}  # lead model stores these as Yes/No


def _model(module: str, settings: Settings) -> ScoringModel:
    path = settings.model_path(module, DATASET_FOR[module])
    model = model_store.get(
        path,
        not_found_hint=f"No {module} model yet. Run `revpilot-ingest {DATASET_FOR[module]}`.",
    )
    if not isinstance(model, ScoringModel):
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, f"{path.name} is not a scoring model"
        )
    return model


@router.get("/{module}/model")
def model_info(module: Module, settings: Settings = Depends(settings_dep)) -> dict[str, Any]:
    model = _model(module, settings)
    return {
        "module": module,
        "dataset": DATASET_FOR[module],
        "trained_at": model.trained_at,
        "version": model.version,
        "baseline_probability": round(model.baseline_probability, 4),
        "metrics": model.metrics,
        "top_coefficients": model.coefficients(15),
        "input_schema": model.input_schema(),
    }


class ScoreRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(min_length=1, max_length=1_000)


def _frame(model: ScoringModel, rows: list[dict[str, Any]]) -> pd.DataFrame:
    fields = {f["name"]: f for f in model.input_schema()}
    missing = sorted({name for row in rows for name in fields if name not in row})
    if missing:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, f"Missing fields: {', '.join(missing)}"
        )
    frame = pd.DataFrame(rows)
    for name, spec in fields.items():
        if spec["type"] == "number":
            frame[name] = pd.to_numeric(frame[name], errors="coerce")
            if frame[name].isna().any() or (frame[name] < 0).any():
                raise HTTPException(
                    status.HTTP_422_UNPROCESSABLE_CONTENT, f"{spec['label']} must be a number >= 0"
                )
        elif name in BOOLEAN_AS_CATEGORY:
            frame[name] = frame[name].map(lambda v: "Yes" if v in (True, "Yes", "yes", 1) else "No")
        else:
            frame[name] = frame[name].astype(str)
    return frame


@router.post("/{module}/score")
def score(
    module: Module, body: ScoreRequest, settings: Settings = Depends(settings_dep)
) -> dict[str, Any]:
    """Score new leads or customers (fields from the model's input schema)."""
    model = _model(module, settings)
    frame = _frame(model, body.rows)
    scored = model.score(frame)
    results = []
    actions = (
        retention_actions(model, frame, scored["probability"].to_numpy())
        if module == "churn"
        else None
    )
    for i, (_, row) in enumerate(scored.iterrows()):
        p = float(row["probability"])
        item = {
            "probability": round(p, 4),
            "score": float(row["score"]),
            "grade": risk_band(p) if module == "churn" else grade(float(row["score"])),
            "reasons": row["reasons"],
        }
        if actions is not None:
            item["recommended_action"] = actions[i]
        results.append(item)
    return {
        "module": module,
        "baseline_probability": round(model.baseline_probability, 4),
        "results": results,
    }


@router.get("/{module}/entities")
def entities(
    module: Module,
    grades: list[str] | None = Query(
        default=None, description="Grades (leads A-D) or risk bands (churn H/M/L)"
    ),
    limit: int = Query(default=100, ge=1, le=5_000),
    offset: int = Query(default=0, ge=0),
    engine: Engine = Depends(engine_dep),
) -> dict[str, Any]:
    """Stored out-of-fold scores for open leads / current customers, highest probability first."""
    table = EntityScore.__table__
    where = [table.c.module == module, table.c.dataset == DATASET_FOR[module]]
    if grades:
        where.append(table.c.grade.in_(grades))
    with engine.connect() as conn:
        total = conn.execute(select(func.count()).select_from(table).where(*where)).scalar_one()
        counts: dict[str, int] = dict(
            conn.execute(
                select(table.c.grade, func.count())
                .where(table.c.module == module, table.c.dataset == DATASET_FOR[module])
                .group_by(table.c.grade)
            ).all()
        )
        rows = (
            conn.execute(
                select(table)
                .where(*where)
                .order_by(table.c.probability.desc())
                .offset(offset)
                .limit(limit)
            )
            .mappings()
            .all()
        )
    return {
        "module": module,
        "dataset": DATASET_FOR[module],
        "total": total,
        "grade_counts": counts,
        "items": [
            {
                k: r[k]
                for k in (
                    "entity_id",
                    "label",
                    "probability",
                    "score",
                    "grade",
                    "reasons",
                    "attributes",
                    "monthly_value",
                )
            }
            for r in rows
        ],
    }


@router.get("/churn/drivers")
def churn_drivers(engine: Engine = Depends(engine_dep)) -> dict[str, Any]:
    """Which factors push current customers' churn risk up most often, with revenue at stake."""
    table = EntityScore.__table__
    with engine.connect() as conn:
        rows = conn.execute(
            select(
                table.c.reasons, table.c.probability, table.c.monthly_value, table.c.grade
            ).where(table.c.module == "churn", table.c.dataset == "telco")
        ).all()
    drivers: dict[str, dict[str, float]] = {}
    for reasons, p, monthly, band in rows:
        if band == "L":
            continue
        top = next((r for r in reasons if r["impact"] > 0), None)
        if top is None:
            continue
        key = f"{top['label']}: {top['value']}" if isinstance(top["value"], str) else top["label"]
        d = drivers.setdefault(key, {"customers": 0, "revenue_at_risk": 0.0, "avg_impact": 0.0})
        d["customers"] += 1
        d["revenue_at_risk"] += float(p) * float(monthly or 0)
        d["avg_impact"] += top["impact"]
    ranked = sorted(drivers.items(), key=lambda kv: kv[1]["revenue_at_risk"], reverse=True)
    out = [
        {
            "driver": k,
            "customers": int(v["customers"]),
            "revenue_at_risk": round(v["revenue_at_risk"], 2),
            "avg_impact_points": round(v["avg_impact"] / v["customers"], 1),
        }
        for k, v in ranked
    ]
    return {
        "drivers": out[:12],
        "basis": "Top risk-raising factor of each high or medium risk customer",
    }
