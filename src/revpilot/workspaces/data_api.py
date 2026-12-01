"""Workspace-scoped imports and data lifecycle endpoints."""

import csv
import io
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import delete, func, insert, select

from revpilot.api.deps import RateLimiter
from revpilot.workspaces.accounts import audit
from revpilot.workspaces.imports import (
    MAX_BYTES,
    MAX_WORKSPACE_ROWS,
    SCHEMAS,
    ImportError,
    ImportResult,
    Parsed,
    guess_columns,
    parse_file,
    preview_token,
    schema_for,
    validate_rows,
)
from revpilot.workspaces.models import (
    AnalystRequest,
    DataImport,
    DataRow,
    WorkspaceAudit,
    WorkspaceStrategy,
)
from revpilot.workspaces.security import Db, Manager, Owner, Tenant

router = APIRouter(tags=["company data"])
_import_limits = RateLimiter(window_seconds=60)


@dataclass
class Upload:
    filename: str
    data: bytes
    parsed: Parsed


async def read_upload(
    request: Request, access: Manager, filename: Annotated[str, Query(min_length=1, max_length=180)]
) -> Upload:
    _import_limits.check(access.user.id, 30)
    parts = bytearray()
    async for chunk in request.stream():
        if len(parts) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "The workspace import limit is 5 MB.")
        parts.extend(chunk)
    data = bytes(parts)
    filename = PurePosixPath(filename.replace(chr(92), "/")).name
    parsed = await run_in_threadpool(parse_file, filename, data)
    return Upload(filename, data, parsed)


UploadInput = Annotated[Upload, Depends(read_upload)]


def _mapping(value: str) -> dict[str, str]:
    try:
        data = json.loads(value)
    except ValueError as exc:
        raise ImportError("Mapping must be a JSON object.") from exc
    if not isinstance(data, dict) or not all(isinstance(v, str) for v in data.values()):
        raise ImportError("Mapping must contain a source column name for each field.")
    return data


MappingInput = Annotated[str, Query(max_length=6000)]
PreviewToken = Annotated[str, Query(min_length=64, max_length=64)]


def _validate(
    db: Db, workspace_id: str, kind: str, parsed: Parsed, mapping: dict[str, str]
) -> ImportResult:
    existing = set(
        db.scalars(
            select(DataRow.row_key).where(
                DataRow.workspace_id == workspace_id, DataRow.kind == kind
            )
        )
    )
    return validate_rows(kind, parsed, mapping, existing)


def import_summary(record: DataImport) -> dict:
    return {
        "id": record.id,
        "kind": record.kind,
        "filename": record.filename,
        "imported": record.imported,
        "rejected": record.rejected,
        "skipped": record.skipped,
        "created_at": record.created_at,
        "deleted_at": record.deleted_at,
    }


@router.get("/workspaces/{workspace_id}/import-types")
def import_types(access: Tenant) -> dict:
    return {kind: [asdict(column) for column in columns] for kind, columns in SCHEMAS.items()}


@router.get("/workspaces/{workspace_id}/imports/template/{kind}")
def sample(kind: str, access: Tenant) -> Response:
    buffer = io.StringIO(newline="")
    csv.writer(buffer).writerow([column.name for column in schema_for(kind)])
    return Response(
        buffer.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{kind}.csv"'},
    )


@router.post("/workspaces/{workspace_id}/imports/{kind}/inspect")
def inspect_file(kind: str, upload: UploadInput) -> dict:
    return {
        "headers": upload.parsed.headers,
        "sample": [row[: len(upload.parsed.headers)] for _, row in upload.parsed.rows[:8]],
        "mapping": guess_columns(kind, upload.parsed.headers),
        "row_count": len(upload.parsed.rows),
    }


@router.post("/workspaces/{workspace_id}/imports/{kind}/preview")
def preview(kind: str, upload: UploadInput, mapping: MappingInput, access: Manager, db: Db) -> dict:
    columns = _mapping(mapping)
    valid = _validate(db, access.workspace.id, kind, upload.parsed, columns)
    return {
        "accepted": len(valid.accepted),
        "rejected": valid.rejected,
        "skipped": valid.skipped,
        "errors": valid.errors,
        "sample": list(valid.accepted.values())[:8],
        "preview_token": preview_token(upload.data, kind, columns),
    }


@router.post("/workspaces/{workspace_id}/imports/{kind}/confirm", status_code=201)
def confirm(
    kind: str,
    upload: UploadInput,
    mapping: MappingInput,
    token: PreviewToken,
    access: Manager,
    db: Db,
) -> dict:
    columns = _mapping(mapping)
    if token != preview_token(upload.data, kind, columns):
        raise ImportError("Preview this file and column mapping before importing.")
    company = access.workspace
    # Serialize imports and deletes for a workspace. The unique row key also enforces integrity.
    db.refresh(company, with_for_update=True)
    valid = _validate(db, company.id, kind, upload.parsed, columns)
    active_rows = (
        db.scalar(
            select(func.count()).select_from(DataRow).where(DataRow.workspace_id == company.id)
        )
        or 0
    )
    if active_rows + len(valid.accepted) > MAX_WORKSPACE_ROWS:
        raise HTTPException(409, "This workspace has reached the 40,000-row limit.")
    record = DataImport(
        id=str(uuid4()),
        workspace_id=company.id,
        kind=kind,
        filename=upload.filename,
        imported=len(valid.accepted),
        rejected=valid.rejected,
        skipped=valid.skipped,
    )
    db.add(record)
    db.flush()
    if valid.accepted:
        db.execute(
            insert(DataRow),
            [
                {
                    "workspace_id": company.id,
                    "import_id": record.id,
                    "kind": kind,
                    "row_key": key,
                    "values": values,
                }
                for key, values in valid.accepted.items()
            ],
        )
    audit(db, access, "import.created", record.id)
    db.commit()
    return {**import_summary(record), "errors": valid.errors}


@router.get("/workspaces/{workspace_id}/imports")
def import_history(access: Tenant, db: Db) -> list[dict]:
    rows = db.scalars(
        select(DataImport)
        .where(DataImport.workspace_id == access.workspace.id)
        .order_by(DataImport.created_at.desc(), DataImport.id)
        .limit(200)
    )
    return [import_summary(row) for row in rows]


@router.delete("/workspaces/{workspace_id}/imports/item/{import_id}", status_code=204)
def delete_import(import_id: str, access: Manager, db: Db) -> Response:
    company = access.workspace
    db.refresh(company, with_for_update=True)
    record = db.scalar(
        select(DataImport).where(
            DataImport.id == import_id,
            DataImport.workspace_id == company.id,
            DataImport.deleted_at.is_(None),
        )
    )
    if record is None:
        raise HTTPException(404, "Import not found.")
    db.execute(
        delete(DataRow).where(DataRow.workspace_id == company.id, DataRow.import_id == record.id)
    )
    record.deleted_at = datetime.now(UTC)
    audit(db, access, "import.deleted", record.id)
    db.commit()
    return Response(status_code=204)


@router.get("/workspaces/{workspace_id}/audit")
def audit_history(access: Manager, db: Db) -> list[dict]:
    rows = db.scalars(
        select(WorkspaceAudit)
        .where(WorkspaceAudit.workspace_id == access.workspace.id)
        .order_by(WorkspaceAudit.id.desc())
        .limit(200)
    )
    return [
        {
            "event": row.event,
            "actor": row.user_id,
            "target": row.target,
            "created_at": row.created_at,
        }
        for row in rows
    ]


@router.get("/workspaces/{workspace_id}/export")
def workspace_export(access: Owner, db: Db) -> dict:
    company = access.workspace
    records = db.scalars(select(DataImport).where(DataImport.workspace_id == company.id))
    rows = db.scalars(select(DataRow).where(DataRow.workspace_id == company.id))
    requests = db.scalars(select(AnalystRequest).where(AnalystRequest.workspace_id == company.id))
    plans = db.scalars(
        select(WorkspaceStrategy).where(WorkspaceStrategy.workspace_id == company.id)
    )
    result = {
        "strategies": [
            {"id": row.id, "created_at": row.created_at, **row.content} for row in plans
        ],
        "profile": company.profile,
        "business": company.business,
        "assumptions": company.assumptions,
        "imports": [import_summary(record) for record in records],
        "rows": [{"dataset": row.kind, "import_id": row.import_id, **row.values} for row in rows],
        "analyst_history": [
            {
                "id": entry.id,
                "question": entry.question,
                "answer": entry.answer,
                "created_at": entry.created_at,
            }
            for entry in requests
        ],
    }
    audit(db, access, "workspace.exported")
    db.commit()
    return result


@router.delete("/workspaces/{workspace_id}", status_code=204)
def delete_workspace(
    access: Owner, db: Db, confirm_name: Annotated[str, Query(max_length=120)]
) -> Response:
    company = access.workspace
    db.refresh(company, with_for_update=True)
    if confirm_name != company.name:
        raise HTTPException(422, "Enter the exact workspace name to delete it.")
    # The audit contents are erased with the rest of the workspace on purpose.
    db.delete(company)
    db.commit()
    return Response(status_code=204)
