"""Bounded CSV/XLSX parsing, canonical column mapping, and row validation."""

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import PurePath
from typing import Any
from zipfile import BadZipFile, ZipFile

from defusedxml.common import DefusedXmlException
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

MAX_BYTES = 5 * 1024 * 1024
MAX_ROWS = 10_000
MAX_COLUMNS = 48
MAX_WORKSPACE_ROWS = 40_000


class ImportError(ValueError):
    pass


@dataclass(frozen=True)
class Column:
    name: str
    kind: str = "text"
    required: bool = False
    aliases: tuple[str, ...] = ()


def identifier(name: str, *aliases: str) -> Column:
    return Column(name, required=True, aliases=aliases)


def dated(name: str, *aliases: str, required: bool = True) -> Column:
    return Column(name, "date", required, aliases)


def amount(name: str, *aliases: str, required: bool = True) -> Column:
    return Column(name, "money", required, aliases)


CHANNEL = Column("channel", aliases=("source", "acquisition_channel", "marketing_channel"))
EMAIL = Column("email", "email", aliases=("customer_email", "email_address"))
CUSTOMER = identifier("customer_id", "account_id", "client_id")
SPEND = amount("spend", "cost", "marketing_expenditure", "amount")
REVENUE = amount("revenue", "amount", "sales", "net_revenue")
DATE = dated("date", "period", "transaction_date", "month")
SCHEMAS = {
    "leads": (
        identifier("lead_id", "id", "prospect_id"),
        dated("created_date", "date"),
        CHANNEL,
        EMAIL,
        Column("qualified", "bool", aliases=("is_qualified", "mql")),
        Column("converted", "bool", aliases=("won", "is_converted", "enrolled")),
        dated("converted_date", "won_date", required=False),
        Column("converted_customer_id", aliases=("customer_id", "won_account_id")),
        Column("engagement", "number", aliases=("engagement_score", "website_visits")),
    ),
    "customers": (
        CUSTOMER,
        EMAIL,
        Column("industry"),
        Column("country"),
        Column("employee_count", "integer", aliases=("employees", "company_size")),
        amount("annual_revenue", required=False),
        amount("previous_purchases", "lifetime_spend", required=False),
        Column("engagement", "number", aliases=("engagement_score",)),
        dated("snapshot_date", "as_of", required=False),
        Column("churned", "bool", aliases=("churn_label", "is_churned")),
        Column("tenure_months", "integer", aliases=("tenure",)),
        amount("monthly_value", "monthly_charge", required=False),
        Column("plan", aliases=("plan_name", "subscription_plan")),
    ),
    "revenue": (
        identifier("revenue_id", "id", "invoice_id", "order_id"),
        DATE,
        REVENUE,
        Column("customer_id", aliases=("account_id",)),
        CHANNEL,
    ),
    "sales": (
        identifier("sale_id", "id", "order_id"),
        DATE,
        REVENUE,
        Column("customer_id", aliases=("account_id",)),
        CHANNEL,
    ),
    "marketing_spend": (
        identifier("spend_id", "id", "transaction_id"),
        DATE,
        SPEND,
        CHANNEL,
    ),
    "campaigns": (
        identifier("campaign_id", "id"),
        DATE,
        CHANNEL,
        Column("campaign_name"),
        SPEND,
        Column("impressions", "integer"),
        Column("clicks", "integer"),
        Column("leads", "integer"),
        Column("conversions", "integer"),
    ),
    "subscriptions": (
        identifier("subscription_id", "id"),
        CUSTOMER,
        dated("started_date", "start_date", "date"),
        dated("ended_date", "end_date", "cancelled_date", required=False),
        amount("monthly_value", "mrr", "monthly_revenue", required=False),
    ),
    "churn": (
        identifier("event_id", "id", "churn_id"),
        CUSTOMER,
        dated("churn_date", "date", "end_date"),
        Column("reason"),
    ),
    "product_usage": (
        identifier("event_id", "id", "usage_id"),
        CUSTOMER,
        DATE,
        Column("event", aliases=("action", "event_name")),
        Column("quantity", "number", aliases=("count", "value")),
    ),
}
# Campaign exports can contain one observation per period for the same campaign.
KEY_FIELDS = {"campaigns": ("campaign_id", "date")}


@dataclass
class Parsed:
    headers: list[str]
    rows: list[tuple[int, list[str]]]


def _label(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.date().isoformat()
    return str(value).strip()


def _xlsx(data: bytes) -> list[list[str]]:
    with ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        if len(entries) > 250 or sum(entry.file_size for entry in entries) > 30 * 1024**2:
            raise ImportError("This Excel archive expands beyond the allowed limit.")
        if any(
            entry.flag_bits & 1
            or "vbaproject" in entry.filename.lower()
            or entry.filename.startswith(("xl/externalLinks/", "xl/embeddings/"))
            for entry in entries
        ):
            raise ImportError("Use an unencrypted workbook without macros or external links.")
    book = load_workbook(io.BytesIO(data), read_only=True, data_only=False, keep_links=False)
    try:
        if not book.worksheets:
            raise ImportError("The workbook has no worksheets.")
        sheet = book.worksheets[0]
        if (sheet.max_column or 0) > MAX_COLUMNS or (sheet.max_row or 0) > MAX_ROWS + 1:
            raise ImportError("The first worksheet exceeds the row or column limit.")
        rows: list[list[str]] = []
        for cells in sheet.iter_rows(max_col=MAX_COLUMNS + 1):
            if len(rows) >= MAX_ROWS + 1:
                raise ImportError("Use at most 10,000 data rows per import.")
            if any(getattr(cell, "data_type", None) == "f" for cell in cells):
                raise ImportError("Replace Excel formulas with their values before uploading.")
            row = [_cell(cell.value) for cell in cells]
            while row and not row[-1]:
                row.pop()
            rows.append(row)
        return rows
    finally:
        book.close()


def parse_file(filename: str, data: bytes) -> Parsed:
    if not data or len(data) > MAX_BYTES:
        raise ImportError("Choose a non-empty file no larger than 5 MB.")
    ext = PurePath(filename).suffix.lower()
    try:
        if ext == ".xlsx":
            raw = _xlsx(data)
        elif ext == ".csv":
            stream = io.StringIO(data.decode("utf-8-sig"), newline="")
            raw = []
            for row in csv.reader(stream, strict=True):
                if len(raw) >= MAX_ROWS + 1:
                    raise ImportError("Use at most 10,000 data rows per import.")
                raw.append([value.strip() for value in row])
        else:
            raise ImportError("Upload a UTF-8 CSV or an Excel .xlsx file.")
    except ImportError:
        raise
    except (
        BadZipFile,
        csv.Error,
        UnicodeError,
        InvalidFileException,
        DefusedXmlException,
        KeyError,
        OSError,
        SyntaxError,
        ValueError,
        IndexError,
        TypeError,
        OverflowError,
    ) as exc:
        raise ImportError("The file could not be read. Check its format and encoding.") from exc
    if not raw or not raw[0] or not any(raw[0]):
        raise ImportError("The first row must contain headers.")
    headers = raw[0]
    normalized = [_label(value) for value in headers]
    if len(headers) > MAX_COLUMNS or any(not name or len(name) > 100 for name in normalized):
        raise ImportError("Use at most 48 non-empty, readable column names.")
    if len(set(normalized)) != len(headers):
        raise ImportError("Column names must be unique.")
    if any(len(value) > 100 for value in headers):
        raise ImportError("Column names may have at most 100 characters.")
    rows = [(i, row) for i, row in enumerate(raw[1:], 2) if any(row)]
    if not rows:
        raise ImportError("The file has headers but no data rows.")
    return Parsed(headers, rows)


def schema_for(kind: str) -> tuple[Column, ...]:
    if kind not in SCHEMAS:
        raise ImportError("Choose a supported dataset type.")
    return SCHEMAS[kind]


def guess_columns(kind: str, headers: list[str]) -> dict[str, str]:
    normalized = {_label(header): header for header in headers}
    return {
        column.name: normalized[found]
        for column in schema_for(kind)
        if (
            found := next(
                (name for name in (column.name, *column.aliases) if name in normalized), None
            )
        )
    }


def _value(column: Column, text: str) -> Any:
    if not text:
        if column.required:
            raise ValueError("required value missing")
        return None
    if len(text) > 254 or any(ord(char) < 32 for char in text):
        raise ValueError("value is too long or contains control characters")
    if column.kind == "date":
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            raise ValueError("Use YYYY-MM-DD.")
        return date.fromisoformat(text).isoformat()
    if column.kind == "bool":
        options = {"1": True, "true": True, "yes": True, "0": False, "false": False, "no": False}
        try:
            return options[text.lower()]
        except KeyError as exc:
            raise ValueError("use true/false, yes/no or 1/0") from exc
    if column.kind in {"money", "number", "integer"}:
        parsed = Decimal(text)
        if not parsed.is_finite() or not 0 <= parsed <= 10**12:
            raise ValueError("use a finite, non-negative number")
        if column.kind == "integer":
            if parsed != parsed.to_integral_value():
                raise ValueError("use a whole number")
            return int(parsed)
        if column.kind == "money" and parsed != parsed.quantize(Decimal("0.01")):
            raise ValueError("use up to two decimal places")
        return float(parsed)
    if column.kind == "email":
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", text):
            raise ValueError("use a valid email address")
        return text.lower()
    if column.name == "channel":
        return " ".join(text.casefold().split())
    return text


@dataclass
class ImportResult:
    accepted: dict[str, dict[str, Any]]
    rejected: int
    skipped: int
    errors: list[dict[str, Any]]


def validate_rows(
    kind: str, parsed: Parsed, mapping: dict[str, str], existing: set[str]
) -> ImportResult:
    columns = schema_for(kind)
    available = {column.name for column in columns}
    if not set(mapping) <= available or not set(mapping.values()) <= set(parsed.headers):
        raise ImportError("The mapping contains an unknown field or source column.")
    if len(set(mapping.values())) != len(mapping):
        raise ImportError("Map each source column to at most one field.")
    missing = [column.name for column in columns if column.required and column.name not in mapping]
    if missing:
        raise ImportError("Map required fields: " + ", ".join(missing))
    mapped = [
        (column, parsed.headers.index(mapping[column.name]))
        for column in columns
        if column.name in mapping
    ]
    accepted: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []
    rejected = skipped = 0
    for number, row in parsed.rows:
        values = {}
        problem = None
        if len(row) > len(parsed.headers):
            problem = "row contains more values than the header"
        else:
            for column, index in mapped:
                try:
                    if (
                        value := _value(column, row[index] if index < len(row) else "")
                    ) is not None:
                        values[column.name] = value
                except (ValueError, InvalidOperation) as exc:
                    detail = (
                        str(exc)
                        if column.kind not in {"money", "number", "integer", "date"}
                        else (
                            "invalid date (use YYYY-MM-DD)"
                            if column.kind == "date"
                            else "invalid number"
                        )
                    )
                    problem = f"{column.name}: {detail}"
                    break
            if (
                problem is None
                and kind == "subscriptions"
                and "ended_date" in values
                and values["ended_date"] < values["started_date"]
            ):
                problem = "ended_date is earlier than started_date"
            if problem is None and kind == "leads" and "converted_date" in values:
                if values["converted_date"] < values["created_date"]:
                    problem = "converted_date is earlier than created_date"
                elif values.get("converted") is False:
                    problem = "converted_date requires a converted lead"
                else:
                    values["converted"] = True
        if problem:
            rejected += 1
            if len(errors) < 100:
                errors.append({"row": number, "reason": problem})
            continue
        identity = [values[name] for name in KEY_FIELDS.get(kind, (columns[0].name,))]
        key = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()
        if key in existing or key in accepted:
            skipped += 1
        else:
            accepted[key] = values
    return ImportResult(accepted, rejected, skipped, errors)


def preview_token(data: bytes, kind: str, mapping: dict[str, str]) -> str:
    contract = json.dumps([kind, mapping], sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(data + b"\0" + contract).hexdigest()
