"""Customer segmentation endpoints: upload a CSV or segment the database's customers."""

import io
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import Response
from pydantic import BaseModel

from revpilot.api.deps import tables_dep
from revpilot.data.tables import FunnelTables
from revpilot.ml.features import customer_table
from revpilot.ml.segmentation import (
    OPTIONAL_COLUMNS,
    REQUIRED_COLUMNS,
    ValidationError,
    segment_customers,
    validate_customers,
)

router = APIRouter(prefix="/segmentation", tags=["segmentation"])

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class Segment(BaseModel):
    segment: str
    customers: int
    share: float
    total_purchases_usd: float
    purchase_share: float
    avg_purchases_usd: float
    avg_engagement: float
    median_employees: float
    median_revenue_usd: float
    top_industry: str
    top_country: str
    description: str
    recommended_action: str


class SegmentationResponse(BaseModel):
    source: str
    rows_received: int
    rows_used: int
    dropped_rows: int
    warnings: list[str]
    k: int
    silhouette: float
    silhouette_by_k: dict[int, float]
    segments: list[Segment]
    assignments: list[dict[str, Any]]


class SchemaResponse(BaseModel):
    required: list[str]
    optional: list[str]
    notes: list[str]


def _run(raw: pd.DataFrame, k: int | None, source: str) -> SegmentationResponse:
    try:
        report = validate_customers(raw)
        result = segment_customers(report.data, k=k)
    except ValidationError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, {"errors": exc.errors}) from exc
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, {"errors": [str(exc)]}) from exc

    assignments = result.assignments.round(2)
    return SegmentationResponse(
        source=source,
        rows_received=len(raw),
        rows_used=len(report.data),
        dropped_rows=report.dropped_rows,
        warnings=report.warnings,
        k=result.k,
        silhouette=round(result.silhouette, 4),
        silhouette_by_k=result.silhouette_by_k,
        segments=[
            Segment.model_validate(row) for row in result.segments.round(4).to_dict("records")
        ],
        assignments=assignments.astype(object).where(assignments.notna(), None).to_dict("records"),
    )


@router.get("/schema", response_model=SchemaResponse)
def upload_schema() -> SchemaResponse:
    return SchemaResponse(
        required=[*REQUIRED_COLUMNS, "engagement_score or engagement_level"],
        optional=[c for c in OPTIONAL_COLUMNS if not c.startswith("engagement")],
        notes=[
            "Headers are case-insensitive; common names like 'Company Size' or 'Revenue' work.",
            "engagement_score is 0-100; engagement_level may be Low, Medium or High.",
            "Rows with invalid values are skipped and listed as warnings.",
            "Maximum 100,000 rows / 10 MB.",
        ],
    )


@router.get("/sample.csv", response_class=Response)
def sample_csv(tables: FunnelTables = Depends(tables_dep)) -> Response:
    """The database's customers in upload format, to try the upload flow."""
    csv = customer_table(tables).round(2).to_csv(index=False)
    return Response(
        csv,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="revpilot_customers_sample.csv"'},
    )


@router.post("/upload", response_model=SegmentationResponse)
async def segment_upload(
    file: UploadFile = File(...),
    k: int | None = Query(
        default=None, ge=2, le=10, description="Number of segments; auto if empty"
    ),
) -> SegmentationResponse:
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "File is larger than 10 MB.")
    try:
        raw = pd.read_csv(io.BytesIO(content))
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            {"errors": [f"Could not read the CSV file: {exc}"]},
        ) from exc
    return _run(raw, k, source=file.filename or "upload")


@router.post("/database", response_model=SegmentationResponse)
def segment_database(
    k: int | None = Query(default=None, ge=2, le=10),
    tables: FunnelTables = Depends(tables_dep),
) -> SegmentationResponse:
    return _run(customer_table(tables), k, source="database")
