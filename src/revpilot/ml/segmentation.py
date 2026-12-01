"""Customer segmentation: validate an uploaded customer table and cluster it.

Pipeline:
1. `validate_customers` normalises column names, coerces types and collects
   row-level errors instead of failing on the first bad value.
2. `segment_customers` clusters on four behavioural/firmographic features with
   K-Means (k chosen by silhouette score unless given), then names each cluster
   from its centroid so the output reads like a business segment, not "cluster 3".
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

REQUIRED_COLUMNS = (
    "industry",
    "employee_count",
    "annual_revenue_usd",
    "country",
    "previous_purchases_usd",
)
OPTIONAL_COLUMNS = ("customer_id", "company_name", "engagement_score", "engagement_level")

# Accepted alternative headers (after lower-casing and replacing spaces/dashes with _).
COLUMN_ALIASES = {
    "id": "customer_id",
    "customer": "customer_id",
    "company": "company_name",
    "name": "company_name",
    "customer_industry": "industry",
    "company_size": "employee_count",
    "employees": "employee_count",
    "revenue": "annual_revenue_usd",
    "annual_revenue": "annual_revenue_usd",
    "location": "country",
    "previous_purchases": "previous_purchases_usd",
    "purchases": "previous_purchases_usd",
    "total_purchases": "previous_purchases_usd",
    "engagement": "engagement_score",
}
ENGAGEMENT_LEVELS = {"low": 20.0, "medium": 50.0, "high": 80.0}

MAX_ROWS = 100_000
MAX_ERRORS_REPORTED = 50
MIN_ROWS_TO_SEGMENT = 20

# Employee count and revenue are highly correlated; using both would weight company
# size double, so they are combined into one standardised "company_size" feature.
FEATURES = ("log_purchases", "engagement_score", "company_size")


class ValidationError(ValueError):
    def __init__(self, errors: list[str]) -> None:
        super().__init__("; ".join(errors))
        self.errors = errors


@dataclass
class ValidationReport:
    data: pd.DataFrame
    dropped_rows: int = 0
    warnings: list[str] = field(default_factory=list)


def _normalise_header(name: str) -> str:
    key = str(name).strip().lower().replace(" ", "_").replace("-", "_")
    return COLUMN_ALIASES.get(key, key)


def validate_customers(raw: pd.DataFrame) -> ValidationReport:
    """Return clean data, or raise ValidationError if the file is unusable.

    Rows with bad values are dropped and reported as warnings, so one typo doesn't
    reject a 10,000-row upload. Missing required columns are a hard error.
    """
    if len(raw) > MAX_ROWS:
        raise ValidationError([f"File has {len(raw):,} rows; the limit is {MAX_ROWS:,}."])

    df = raw.rename(columns=_normalise_header)
    duplicated = sorted({c for c in df.columns if list(df.columns).count(c) > 1})
    if duplicated:
        raise ValidationError([f"Duplicate columns after normalising headers: {duplicated}"])

    has_engagement = "engagement_score" in df.columns or "engagement_level" in df.columns
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if not has_engagement:
        missing.append("engagement_score (or engagement_level)")
    if missing:
        raise ValidationError([f"Missing required column(s): {', '.join(missing)}"])
    if df.empty:
        raise ValidationError(["The file has no data rows."])

    df = df.copy()
    problems: dict[int, list[str]] = {}

    def flag(mask: pd.Series, message: str) -> None:
        for idx in df.index[mask]:
            problems.setdefault(int(idx), []).append(message)

    for column in ("industry", "country"):
        df[column] = df[column].astype("string").str.strip()
        flag(df[column].isna() | (df[column] == ""), f"{column} is empty")

    for column in ("employee_count", "annual_revenue_usd", "previous_purchases_usd"):
        original = df[column]
        df[column] = pd.to_numeric(original, errors="coerce")
        flag(df[column].isna() & original.notna(), f"{column} is not a number")
        flag(original.isna(), f"{column} is empty")
        flag(df[column] < 0, f"{column} is negative")
    flag(df["employee_count"] == 0, "employee_count must be at least 1")

    if "engagement_score" in df.columns:
        original = df["engagement_score"]
        df["engagement_score"] = pd.to_numeric(original, errors="coerce")
        flag(df["engagement_score"].isna(), "engagement_score is missing or not a number")
        flag(
            (df["engagement_score"] < 0) | (df["engagement_score"] > 100),
            "engagement_score must be between 0 and 100",
        )
    else:
        levels = df["engagement_level"].astype("string").str.strip().str.lower()
        df["engagement_score"] = levels.map(ENGAGEMENT_LEVELS).astype(float)
        flag(df["engagement_score"].isna(), "engagement_level must be Low, Medium or High")

    if "customer_id" not in df.columns:
        df["customer_id"] = np.arange(1, len(df) + 1)
    if "company_name" not in df.columns:
        df["company_name"] = "Customer " + df["customer_id"].astype(str)

    warnings = []
    for idx in list(problems)[:MAX_ERRORS_REPORTED]:
        # +2: header is line 1 and pandas rows are 0-based.
        warnings.append(f"Row {idx + 2}: {', '.join(problems[idx])}")
    if len(problems) > MAX_ERRORS_REPORTED:
        warnings.append(f"...and {len(problems) - MAX_ERRORS_REPORTED} more rows with problems.")

    clean = df.drop(index=list(problems))
    if len(clean) < MIN_ROWS_TO_SEGMENT:
        message = f"Only {len(clean)} valid rows; at least {MIN_ROWS_TO_SEGMENT} are needed."
        raise ValidationError([message, *warnings])

    columns = ["customer_id", "company_name", *REQUIRED_COLUMNS, "engagement_score"]
    clean = clean[columns].reset_index(drop=True)
    clean["employee_count"] = clean["employee_count"].round().astype(int)
    return ValidationReport(data=clean, dropped_rows=len(problems), warnings=warnings)


# --- Segment naming ------------------------------------------------------------

SEGMENT_PLAYBOOK = {
    "High-value customers": (
        "Your best accounts: high spend and high engagement.",
        "Protect and expand: account management, upsell, referral and case-study asks.",
    ),
    "At-risk high-value": (
        "High spend but engagement is fading.",
        "Intervene now: customer-success check-in, usage review, renewal incentives.",
    ),
    "Likely to convert": (
        "Highly engaged but little or no spend yet.",
        "Hand to sales: demos, trial support and time-limited offers.",
    ),
    "Potential customers": (
        "Average spend and engagement; room to grow.",
        "Nurture: targeted content, webinars and product-led onboarding.",
    ),
    "Low-engagement": (
        "Low spend and low engagement.",
        "Keep costs low: automated nurture emails; re-score periodically.",
    ),
}


SIZE_QUALIFIERS = {
    2: ["smaller accounts", "larger accounts"],
    3: ["smaller accounts", "mid-size accounts", "larger accounts"],
}


def _base_name(value_z: float, engagement_z: float) -> str:
    if value_z >= 0.4:
        return "High-value customers" if engagement_z >= 0 else "At-risk high-value"
    if engagement_z >= 0.4:
        return "Likely to convert"
    if engagement_z <= -0.4 and value_z <= 0:
        return "Low-engagement"
    return "Potential customers"


def _name_clusters(profile: pd.DataFrame) -> tuple[dict[int, str], dict[int, str]]:
    """Return (cluster -> unique display name, cluster -> playbook base name)."""
    bases = {
        int(c): _base_name(v, e)
        for c, v, e in zip(profile.index, profile["value_z"], profile["engagement_z"], strict=True)
    }
    names = dict(bases)
    for base in set(bases.values()):
        # Clusters sharing a base name are told apart by relative company size.
        group = sorted(
            (c for c, b in bases.items() if b == base),
            key=lambda c: float(profile["median_employees"].loc[c]),
        )
        if len(group) == 1:
            continue
        labels = SIZE_QUALIFIERS.get(len(group), [f"group {i + 1}" for i in range(len(group))])
        for cluster, label in zip(group, labels, strict=True):
            names[cluster] = f"{base} ({label})"
    return names, bases


# --- Clustering ------------------------------------------------------------------


@dataclass
class SegmentationResult:
    assignments: pd.DataFrame  # input rows + segment column
    segments: pd.DataFrame  # one row per segment with profile and playbook
    k: int
    silhouette: float
    silhouette_by_k: dict[int, float]


def _most_common(values: pd.Series) -> str:
    return str(values.mode().iat[0])


def _feature_matrix(data: pd.DataFrame) -> pd.DataFrame:
    size_parts = StandardScaler().fit_transform(
        np.column_stack([np.log1p(data["employee_count"]), np.log1p(data["annual_revenue_usd"])])
    )
    return pd.DataFrame(
        {
            "log_purchases": np.log1p(data["previous_purchases_usd"]).to_numpy(),
            "engagement_score": data["engagement_score"].to_numpy(dtype=float),
            "company_size": size_parts.mean(axis=1),
        }
    )


def segment_customers(
    data: pd.DataFrame, k: int | None = None, k_range: range = range(3, 7), seed: int = 42
) -> SegmentationResult:
    """Cluster validated customer data. If `k` is None, pick it by silhouette score."""
    features = _feature_matrix(data)
    X = StandardScaler().fit_transform(features)

    # Silhouette is O(n^2). Sample the evaluation while fitting every valid row.
    sample = min(len(X), 2_000)
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(len(X), size=sample, replace=False)

    candidates = [k] if k is not None else [c for c in k_range if c < len(X)]
    if not candidates:
        raise ValueError("Not enough rows for the requested number of segments")

    fits: dict[int, tuple[KMeans, float]] = {}
    for c in candidates:
        model = KMeans(n_clusters=c, n_init=10, random_state=seed).fit(X)
        evaluation_idx = sample_idx
        if sample < len(X):
            # Keep at least one member of every cluster, including rare clusters.
            _, representatives = np.unique(model.labels_, return_index=True)
            evaluation_idx = np.union1d(
                sample_idx[: sample - len(representatives)], representatives
            )
        # Bound the pairwise distance chunks on memory-constrained hosts.
        with config_context(working_memory=16):
            score = float(silhouette_score(X[evaluation_idx], model.labels_[evaluation_idx]))
        fits[c] = (model, score)
    best_k = max(fits, key=lambda c: fits[c][1])
    model, best_score = fits[best_k]

    labels = model.labels_
    z = pd.DataFrame(X, columns=list(FEATURES))
    profile = pd.DataFrame(
        {
            "value_z": z.groupby(labels)["log_purchases"].mean(),
            "engagement_z": z.groupby(labels)["engagement_score"].mean(),
            "median_employees": data.groupby(labels)["employee_count"].median(),
        }
    )
    names, bases = _name_clusters(profile)
    base_of = {names[c]: bases[c] for c in names}

    assignments = data.copy()
    assignments["segment"] = [names[int(label)] for label in labels]

    grouped = assignments.groupby("segment")
    segments = pd.DataFrame(
        {
            "customers": grouped.size(),
            "share": grouped.size() / len(assignments),
            "total_purchases_usd": grouped["previous_purchases_usd"].sum(),
            "avg_purchases_usd": grouped["previous_purchases_usd"].mean(),
            "avg_engagement": grouped["engagement_score"].mean(),
            "median_employees": grouped["employee_count"].median(),
            "median_revenue_usd": grouped["annual_revenue_usd"].median(),
            "top_industry": grouped["industry"].agg(_most_common),
            "top_country": grouped["country"].agg(_most_common),
        }
    )
    segments["purchase_share"] = segments["total_purchases_usd"] / max(
        segments["total_purchases_usd"].sum(), 1e-9
    )
    base = segments.index.to_series().map(base_of)
    segments["description"] = base.map(lambda b: SEGMENT_PLAYBOOK[b][0])
    segments["recommended_action"] = base.map(lambda b: SEGMENT_PLAYBOOK[b][1])
    segments = segments.sort_values("avg_purchases_usd", ascending=False).reset_index(
        names="segment"
    )

    return SegmentationResult(
        assignments=assignments,
        segments=segments,
        k=best_k,
        silhouette=best_score,
        silhouette_by_k={c: round(s, 4) for c, (_, s) in fits.items()},
    )
