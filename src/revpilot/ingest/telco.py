"""IBM Telco customer churn: cleaning."""

from pathlib import Path

import pandas as pd

FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load(raw_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    raw = pd.read_csv(raw_dir / "telco" / FILE)
    total = pd.to_numeric(raw["TotalCharges"], errors="coerce")
    blank_total = int(total.isna().sum())

    frame = pd.DataFrame(
        {
            "customer_id": raw["customerID"].astype(str),
            "gender": raw["gender"],
            "senior_citizen": raw["SeniorCitizen"].astype(int).astype(bool),
            "partner": raw["Partner"],
            "dependents": raw["Dependents"],
            "tenure_months": raw["tenure"].astype(int),
            "phone_service": raw["PhoneService"],
            "multiple_lines": raw["MultipleLines"],
            "internet_service": raw["InternetService"],
            "online_security": raw["OnlineSecurity"],
            "online_backup": raw["OnlineBackup"],
            "device_protection": raw["DeviceProtection"],
            "tech_support": raw["TechSupport"],
            "streaming_tv": raw["StreamingTV"],
            "streaming_movies": raw["StreamingMovies"],
            "contract": raw["Contract"],
            "paperless_billing": raw["PaperlessBilling"],
            "payment_method": raw["PaymentMethod"],
            "monthly_charges": raw["MonthlyCharges"].astype(float),
            "total_charges": total.fillna(0.0),
            "churned": raw["Churn"].eq("Yes"),
        }
    )
    if not frame["customer_id"].is_unique:
        raise ValueError("Telco customer ids are not unique")

    notes = [
        f"{len(frame):,} customers; {frame['churned'].mean():.1%} churned in the last month.",
        f"{blank_total} brand-new customers (tenure 0) had blank total charges, set to 0.",
        "The data is a single snapshot: 'churned' means the customer left within the last "
        "month. Risk scores rank current customers by similarity to those who left.",
    ]
    return frame, notes
