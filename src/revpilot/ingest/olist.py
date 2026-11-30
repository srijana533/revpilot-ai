"""Olist: marketing funnel (MQLs, closed deals) joined to marketplace sales.

Mapping to the canonical model
* lead      = MQL (a business that applied to sell on Olist); channel = `origin`
* converted = the MQL appears in closed deals; converted_on = `won_date`
* account   = seller; revenue = seller GMV (item price, excluding freight) per month
* segment   = product category (sales) / business segment (closed deals)

Revenue here is the GMV sellers generate. Olist's own revenue is a commission on GMV,
which the dataset does not include, so anything in Olist's own money terms (LTV, ROI)
uses the editable take-rate assumption and is labelled an estimate.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from revpilot.ingest.canonical import (
    FunnelData,
    build_monthly,
    build_segment_monthly,
    contiguous_active_months,
    finish_leads,
    month_start,
)

logger = logging.getLogger(__name__)

EXCLUDED_STATUSES = ("canceled", "unavailable")
# MQLs before this month convert at 1-5% vs ~14% after; closed-deal records appear
# to start in Dec 2017, so earlier cohorts are likely incomplete.
RELIABLE_FUNNEL_FROM = "2018-01-01"


def _read(folder: Path, name: str, **kwargs: object) -> pd.DataFrame:
    return pd.read_csv(folder / name, **kwargs)  # type: ignore[call-overload]


def load(raw_dir: Path) -> FunnelData:
    funnel_dir, shop_dir = raw_dir / "olist_funnel", raw_dir / "olist_ecommerce"
    notes: list[str] = []

    # --- Funnel ------------------------------------------------------------
    mql = _read(funnel_dir, "olist_marketing_qualified_leads_dataset.csv")
    deals = _read(funnel_dir, "olist_closed_deals_dataset.csv")
    if not deals["mql_id"].is_unique:
        raise ValueError("Olist closed deals contain duplicate MQL ids")

    missing_origin = int(mql["origin"].isna().sum())
    mql["origin"] = mql["origin"].fillna("unknown")
    leads = mql.merge(deals, on="mql_id", how="left")
    won_before_contact = int(
        (pd.to_datetime(leads["won_date"]) < pd.to_datetime(leads["first_contact_date"])).sum()
    )
    leads = finish_leads(
        pd.DataFrame(
            {
                "external_id": leads["mql_id"],
                "channel": leads["origin"],
                "created_on": leads["first_contact_date"],
                "converted": leads["won_date"].notna(),
                "converted_on": leads["won_date"],
                "account_id": leads["seller_id"],
                "segment": leads["business_segment"],
                "lead_type": leads["lead_type"],
                "owner_id": leads["sr_id"],
            }
        )
    )

    # --- Sales ---------------------------------------------------------------
    orders = _read(
        shop_dir,
        "olist_orders_dataset.csv",
        parse_dates=[
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )
    items = _read(shop_dir, "olist_order_items_dataset.csv")
    customers = _read(shop_dir, "olist_customers_dataset.csv")
    sellers = _read(shop_dir, "olist_sellers_dataset.csv")
    products = _read(shop_dir, "olist_products_dataset.csv")
    translation = _read(shop_dir, "product_category_name_translation.csv")
    reviews = _read(shop_dir, "olist_order_reviews_dataset.csv")

    order_months = orders["order_purchase_timestamp"].dt.to_period("M")
    window = contiguous_active_months(order_months.value_counts())
    dropped = int((~order_months.isin(window)).sum())
    notes.append(
        f"Sales window {window.min()} to {window.max()}: {dropped:,} orders in sparse or partial "
        "months at the edges of the export were excluded."
    )

    review_by_order = reviews.groupby("order_id")["review_score"].mean()
    delivered = orders["order_delivered_customer_date"].notna()
    orders["delivered_late"] = np.where(
        delivered,
        orders["order_delivered_customer_date"] > orders["order_estimated_delivery_date"],
        np.nan,
    )
    category = products.merge(translation, on="product_category_name", how="left")
    category["category"] = (
        category["product_category_name_english"]
        .fillna(category["product_category_name"])
        .fillna("unknown")
    )

    sales = (
        items.merge(orders[order_months.isin(window)], on="order_id", how="inner")
        .merge(customers[["customer_id", "customer_unique_id", "customer_state"]], on="customer_id")
        .merge(sellers[["seller_id", "seller_state"]], on="seller_id", how="left")
        .merge(category[["product_id", "category"]], on="product_id", how="left")
    )
    sales["category"] = sales["category"].fillna("unknown")
    sales["review_score"] = sales["order_id"].map(review_by_order)
    sales["purchased_on"] = sales["order_purchase_timestamp"].dt.date
    sales["month"] = month_start(sales["order_purchase_timestamp"]).to_numpy()
    sales["status"] = sales["order_status"]
    sales["valid"] = ~sales["status"].isin(EXCLUDED_STATUSES)
    excluded_items = int((~sales["valid"]).sum())
    notes.append(
        f"{excluded_items:,} order items with status canceled/unavailable are kept for analysis "
        "but excluded from revenue."
    )

    valid = sales[sales["valid"]].assign(revenue=lambda d: d["price"])
    account_months = (
        valid.groupby(["seller_id", "month"])
        .agg(revenue=("price", "sum"), orders=("order_id", "nunique"))
        .reset_index()
        .rename(columns={"seller_id": "account_id"})
    )
    account_months["revenue"] = account_months["revenue"].round(2)

    order_level = valid.drop_duplicates("order_id")
    extras = pd.DataFrame(
        {
            "buyers": valid.groupby(valid["month"])["customer_unique_id"].nunique(),
            "avg_review_score": order_level.groupby("month")["review_score"].mean().round(2),
            "late_delivery_rate": order_level.groupby("month")["delivered_late"].mean().round(4),
        }
    )
    extras.index = pd.PeriodIndex(pd.to_datetime(extras.index), freq="M")
    monthly = build_monthly(account_months, window, extras)

    # --- Data-quality notes -------------------------------------------------------
    won = leads[leads["converted"].astype(bool)]
    activated = won["account_id"].isin(account_months["account_id"])
    early = leads[pd.to_datetime(leads["created_on"]) < pd.Timestamp(RELIABLE_FUNNEL_FROM)]
    notes += [
        f"{missing_origin} MQLs had no origin channel and are grouped as 'unknown'.",
        f"{won_before_contact} closed deal(s) dated before the first contact were clipped to the "
        "contact date.",
        f"MQLs before {RELIABLE_FUNNEL_FROM[:7]} convert at "
        f"{early['converted'].astype(bool).mean():.1%} vs "
        f"{leads['converted'].astype(bool).mean():.1%} overall: closed-deal records appear to "
        "start in Dec 2017, so funnel conversion uses MQLs from Jan 2018 by default.",
        f"Only {activated.sum()} of {len(won)} closed deals ({activated.mean():.0%}) made a sale "
        "within the sales window. Late deals had little time to start selling.",
        "Business segment and lead type are recorded only for closed deals, so they describe "
        "customers, not the MQL population.",
        "Olist's own revenue (commission on GMV) and marketing spend are not in the data; "
        "CAC, LTV and ROI for Olist are estimates from editable assumptions.",
    ]

    sales_table = sales[
        [
            "order_id",
            "order_item_id",
            "seller_id",
            "customer_unique_id",
            "customer_state",
            "seller_state",
            "category",
            "status",
            "purchased_on",
            "month",
            "price",
            "freight_value",
            "review_score",
            "delivered_late",
        ]
    ].rename(columns={"freight_value": "freight"})
    sales_table["seller_state"] = sales_table["seller_state"].fillna("NA")
    sales_table["review_score"] = sales_table["review_score"].round().astype("Int64")
    sales_table["delivered_late"] = sales_table["delivered_late"].map(
        lambda v: None if pd.isna(v) else bool(v)
    )

    lead_months = pd.to_datetime(leads["created_on"])
    return FunnelData(
        leads=leads,
        account_months=account_months,
        monthly=monthly,
        segment_monthly=build_segment_monthly(valid, "category"),
        extra_tables={"olist_sales": sales_table},
        quality_notes=notes,
        periods={
            "revenue": [str(window.min().start_time.date()), str(window.max().start_time.date())],
            "funnel": [str(lead_months.min().date()), str(lead_months.max().date())],
            "funnel_reliable_from": RELIABLE_FUNNEL_FROM,
        },
    )
