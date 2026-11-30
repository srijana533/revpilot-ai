"""X Education lead scoring data: cleaning and leakage control.

Excluded columns and why
* Tags, Lead Quality, Lead Profile, Last Activity, Last Notable Activity: recorded by the
  sales team *after* contacting the lead (e.g. Tags = "Will revert after reading the
  email"). They leak the outcome: with them a model reaches AUC ~0.97, but they don't
  exist when a new lead arrives, so that score would be fiction.
* Asymmetrique indices/scores: an external score computed later, ~46% missing.
* How did you hear / What matters most / Country: >24% missing or a single value.
* Columns with one value (Magazine, cheque, ...) carry no information.
"""

from pathlib import Path

import numpy as np
import pandas as pd

FILE = "Lead Scoring.csv"

LEAKY_COLUMNS = (
    "Tags",
    "Lead Quality",
    "Lead Profile",
    "Last Activity",
    "Last Notable Activity",
    "Asymmetrique Activity Index",
    "Asymmetrique Profile Index",
    "Asymmetrique Activity Score",
    "Asymmetrique Profile Score",
)


def _yes(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().eq("yes")


def _clean_text(series: pd.Series) -> pd.Series:
    # The form's "Select" placeholder means the person didn't answer.
    return series.replace("Select", np.nan).fillna("Unknown").astype(str).str.strip()


def load(raw_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    raw = pd.read_csv(raw_dir / "xeducation" / FILE)
    source = _clean_text(raw["Lead Source"])
    # The export has both "Google" and "google"; map each spelling to the most common one.
    counts = source.value_counts()
    canonical: dict[str, str] = {}
    for spelling in counts.index:  # most common first
        canonical.setdefault(str(spelling).lower(), str(spelling))
    source = source.map(lambda s: canonical[str(s).lower()])

    numeric_missing = int(raw[["TotalVisits", "Page Views Per Visit"]].isna().any(axis=1).sum())
    frame = pd.DataFrame(
        {
            "prospect_id": raw["Prospect ID"].astype(str),
            "lead_number": raw["Lead Number"].astype(int),
            "lead_origin": _clean_text(raw["Lead Origin"]),
            "lead_source": source,
            "do_not_email": _yes(raw["Do Not Email"]),
            "total_visits": raw["TotalVisits"].fillna(0).astype(float),
            "time_on_site_seconds": raw["Total Time Spent on Website"].fillna(0).astype(float),
            "page_views_per_visit": raw["Page Views Per Visit"].fillna(0).astype(float),
            "specialization": _clean_text(raw["Specialization"]),
            "occupation": _clean_text(raw["What is your current occupation"]),
            "city": _clean_text(raw["City"]),
            "free_copy": _yes(raw["A free copy of Mastering The Interview"]),
            "converted": raw["Converted"].astype(int).astype(bool),
        }
    )
    if not frame["prospect_id"].is_unique:
        raise ValueError("X Education prospect ids are not unique")

    notes = [
        f"{len(frame):,} leads, {frame['converted'].mean():.1%} converted (enrolled).",
        "Sales-recorded columns (Tags, Lead Quality, Last Activity, ...) are excluded because "
        "they are filled in after contact and leak the outcome.",
        f"{numeric_missing} leads with missing visit counts were set to 0 visits.",
        "'Select' (form left blank) is treated as Unknown.",
        "The dataset has no dates, so the model is validated with stratified cross-validation "
        "instead of a time split.",
    ]
    return frame, notes
