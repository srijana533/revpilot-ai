"""Fast bulk loading: Postgres COPY when available, batched INSERT otherwise (SQLite tests)."""

import csv
import io
from typing import Any, cast

import pandas as pd
from sqlalchemy import Connection, Table, text


def _copy_rows(conn: Connection, table: Table, frame: pd.DataFrame) -> None:
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False, header=False, na_rep="\\N", quoting=csv.QUOTE_MINIMAL)
    buffer.seek(0)
    columns = ", ".join(f'"{c}"' for c in frame.columns)
    dbapi = conn.connection.dbapi_connection
    assert dbapi is not None
    with dbapi.cursor() as cursor:  # type: ignore[attr-defined]
        sql = f"COPY \"{table.name}\" ({columns}) FROM STDIN WITH (FORMAT csv, NULL '\\N')"
        with cursor.copy(sql) as copy:
            while chunk := buffer.read(1 << 20):
                copy.write(chunk)


def insert_frame(conn: Connection, table: Any, frame: pd.DataFrame) -> int:
    """Insert all rows of `frame` into `table` (a model's `__table__`). Returns row count.

    Column names must match the table's columns.
    """
    table = cast(Table, table)
    if frame.empty:
        return 0
    unknown = set(frame.columns) - set(table.columns.keys())
    if unknown:
        raise ValueError(f"Columns not in {table.name}: {sorted(unknown)}")
    if conn.dialect.name == "postgresql":
        _copy_rows(conn, table, _for_copy(frame))
    else:
        records = cast(
            list[dict[str, Any]], frame.astype(object).where(frame.notna(), None).to_dict("records")
        )
        for start in range(0, len(records), 5_000):
            conn.execute(table.insert(), records[start : start + 5_000])
    return len(frame)


def _for_copy(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in out.columns:
        if out[column].dtype == object:
            sample = out[column].dropna()
            if not sample.empty and isinstance(sample.iloc[0], bool):
                out[column] = out[column].map(lambda v: None if v is None else ("t" if v else "f"))
    return out


def reset_sequence(conn: Connection, table: Table) -> None:
    if conn.dialect.name == "postgresql" and "id" in table.columns:
        conn.execute(
            text(
                f"SELECT setval(pg_get_serial_sequence('{table.name}', 'id'), "
                f"COALESCE((SELECT MAX(id) FROM {table.name}), 1))"
            )
        )
