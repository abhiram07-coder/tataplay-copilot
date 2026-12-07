"""Shared feature building for the churn model (used by part_b.py and copilot.py)."""
import numpy as np
import pandas as pd

AS_OF = pd.Timestamp("2026-03-31")
NUMERIC = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week", "hd_hours_per_week",
           "sports_hours_per_week", "channels_watched", "support_calls_90d", "n_success_6m", "n_failed_6m", "recency_days"]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUMERIC + CATEGORICAL
LEAKY = ["closure_request_logged", "next_cycle_recharge_inr"]   # not known at prediction time


def recharge_features(recharges, as_of=AS_OF):
    """Per-subscriber n_success_6m, n_failed_6m and recency_days from clean recharges dated on or before as_of."""
    r = recharges.copy()
    r["recharge_date"] = pd.to_datetime(r["recharge_date"])
    r = r[r["recharge_date"] <= as_of]
    ok = r[r["status"] == "success"]
    out = pd.DataFrame({
        "n_success_6m": ok.groupby("subscriber_id").size(),
        "n_failed_6m": r[r["status"] == "failed"].groupby("subscriber_id").size(),
        "recency_days": (as_of - ok.groupby("subscriber_id")["recharge_date"].max()).dt.days,
    })
    out.index.name = "subscriber_id"
    return out.reset_index()


def build_features(subscribers, recharges, as_of=AS_OF):
    """Join the three recharge features to the subscriber rows.

    Counts are 0 for subscribers with no matching recharge rows; recency_days stays missing when there is no success.
    Python None values (e.g. from SQLite) are converted to NaN so the pipeline imputes them."""
    df = subscribers.merge(recharge_features(recharges, as_of), on="subscriber_id", how="left")
    df[["n_success_6m", "n_failed_6m"]] = df[["n_success_6m", "n_failed_6m"]].fillna(0).astype(int)
    df = df.replace({None: np.nan})
    df["recency_days"] = df["recency_days"].astype(float)
    return df
