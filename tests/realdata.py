"""Small, deterministic stand-ins for the real datasets, so tests never need Kaggle files.

* `load_hand_built_olist`: a tiny funnel with numbers simple enough to verify by hand.
* `make_xeducation` / `make_telco`: synthetic rows in the real tables' shapes, with signal.
"""

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
from sqlalchemy import Engine, delete

from revpilot.db.bulk import insert_frame
from revpilot.db.models import (
    DatasetRecord,
    GTMAccountMonth,
    GTMLead,
    GTMMonthly,
    TelcoCustomer,
    XEducationLead,
)
from revpilot.ingest.canonical import build_monthly, finish_leads


def register(
    engine: Engine,
    key: str,
    kind: str,
    currency: str,
    modules: list[str],
    periods: dict | None = None,
) -> None:
    with engine.begin() as conn:
        conn.execute(delete(DatasetRecord).where(DatasetRecord.key == key))
        conn.execute(
            DatasetRecord.__table__.insert().values(
                key=key,
                modules=modules,
                kind=kind,
                title=f"Test {key}",
                source_url="",
                license="test",
                currency=currency,
                rows={},
                quality_notes=["test data"],
                periods=periods or {},
                loaded_at=datetime.now(UTC),
            )
        )


def load_hand_built_olist(engine: Engine) -> None:
    """Funnel: Jan 2018 leads (plus one Dec 2017 lead before the reliable window).

    paid_search: 100 leads, 20 converted, 10 of them sell 1,000/month Jan-Jun.
    organic_search: 50 leads, 5 converted, all 5 sell 1,000/month Jan-Feb then stop.
    Expected (take rate 0.10): churn 5/40 = 0.125 -> lifetime 8 months; ARPA 1,000; monthly
    value 100; LTV 800; overall activation 15/25 = 0.6; value per conversion 480.
    """
    rows = []
    for i in range(100):
        won = i < 20
        rows.append(
            (
                "paid_search",
                f"p{i}",
                date(2018, 1, 5),
                won,
                f"P{i}" if won and i < 10 else (f"PX{i}" if won else None),
            )
        )
    for i in range(50):
        won = i < 5
        rows.append(("organic_search", f"o{i}", date(2018, 1, 9), won, f"O{i}" if won else None))
    rows.append(("paid_search", "early", date(2017, 12, 20), False, None))
    leads = finish_leads(
        pd.DataFrame(
            {
                "external_id": [r[1] for r in rows],
                "channel": [r[0] for r in rows],
                "created_on": [r[2] for r in rows],
                "converted": [r[3] for r in rows],
                "converted_on": [date(2018, 1, 20) if r[3] else None for r in rows],
                "account_id": [r[4] for r in rows],
                "segment": None,
                "lead_type": None,
                "owner_id": None,
            }
        )
    )
    months = [date(2018, m, 1) for m in range(1, 7)]
    account_months = pd.DataFrame(
        [(f"P{i}", m, 1000.0, 3) for i in range(10) for m in months]
        + [(f"O{i}", m, 1000.0, 3) for i in range(5) for m in months[:2]],
        columns=["account_id", "month", "revenue", "orders"],
    )
    monthly = build_monthly(account_months, pd.period_range("2018-01", "2018-06", freq="M"))
    with engine.begin() as conn:
        insert_frame(conn, GTMLead.__table__, leads.assign(dataset="olist"))
        insert_frame(conn, GTMAccountMonth.__table__, account_months.assign(dataset="olist"))
        insert_frame(conn, GTMMonthly.__table__, monthly.assign(dataset="olist"))
    register(engine, "olist", "real", "BRL", ["funnel"], {"funnel_reliable_from": "2018-01-01"})


def make_xeducation(n: int = 800, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    occupation = rng.choice(
        ["Unemployed", "Working Professional", "Student", "Unknown"], n, p=[0.6, 0.15, 0.1, 0.15]
    )
    source = rng.choice(
        ["Google", "Direct Traffic", "Olark Chat", "Organic Search", "Reference"], n
    )
    time_on_site = rng.gamma(2.0, 300.0, n)
    logit = (
        -1.2
        + 1.8 * (occupation == "Working Professional")
        + 0.002 * time_on_site
        - 0.8 * (source == "Olark Chat")
    )
    converted = rng.random(n) < 1 / (1 + np.exp(-logit))
    return pd.DataFrame(
        {
            "prospect_id": [f"x{i}" for i in range(n)],
            "lead_number": np.arange(100_000, 100_000 + n),
            "lead_origin": rng.choice(["API", "Landing Page Submission", "Lead Add Form"], n),
            "lead_source": source,
            "do_not_email": rng.random(n) < 0.08,
            "total_visits": rng.poisson(3, n).astype(float),
            "time_on_site_seconds": time_on_site.round(0),
            "page_views_per_visit": rng.gamma(2, 1.2, n).round(1),
            "specialization": rng.choice(["Finance", "HR", "Marketing", "Unknown"], n),
            "occupation": occupation,
            "city": rng.choice(["Mumbai", "Thane", "Unknown"], n),
            "free_copy": rng.random(n) < 0.3,
            "converted": converted,
        }
    )


def make_telco(n: int = 900, seed: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.2])
    tenure = rng.integers(0, 72, n)
    security = rng.choice(["No", "Yes", "No internet service"], n)
    charges = rng.uniform(20, 115, n).round(2)
    logit = (
        -1.0
        + 1.6 * (contract == "Month-to-month")
        - 0.04 * tenure
        + 0.6 * (security == "No")
        + 0.01 * charges
    )
    churned = rng.random(n) < 1 / (1 + np.exp(-logit))
    yes_no = lambda: rng.choice(["Yes", "No"], n)  # noqa: E731
    return pd.DataFrame(
        {
            "customer_id": [f"C{i:04d}" for i in range(n)],
            "gender": rng.choice(["Male", "Female"], n),
            "senior_citizen": rng.random(n) < 0.15,
            "partner": yes_no(),
            "dependents": yes_no(),
            "tenure_months": tenure,
            "phone_service": yes_no(),
            "multiple_lines": rng.choice(["Yes", "No", "No phone service"], n),
            "internet_service": rng.choice(["DSL", "Fiber optic", "No"], n),
            "online_security": security,
            "online_backup": rng.choice(["Yes", "No", "No internet service"], n),
            "device_protection": rng.choice(["Yes", "No", "No internet service"], n),
            "tech_support": rng.choice(["Yes", "No", "No internet service"], n),
            "streaming_tv": rng.choice(["Yes", "No", "No internet service"], n),
            "streaming_movies": rng.choice(["Yes", "No", "No internet service"], n),
            "contract": contract,
            "paperless_billing": yes_no(),
            "payment_method": rng.choice(
                ["Electronic check", "Mailed check", "Credit card (automatic)"], n
            ),
            "monthly_charges": charges,
            "total_charges": (charges * np.maximum(tenure, 0)).round(2),
            "churned": churned,
        }
    )


def load_scoring_data(engine: Engine) -> None:
    with engine.begin() as conn:
        insert_frame(conn, XEducationLead.__table__, make_xeducation())
        insert_frame(conn, TelcoCustomer.__table__, make_telco())
    register(engine, "xeducation", "real", "INR", ["leads"])
    register(engine, "telco", "real", "USD", ["churn"])
