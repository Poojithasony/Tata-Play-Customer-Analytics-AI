import pandas as pd


def build_feature_table(subscribers, recharges, cutoff_date="2026-03-31"):
    """
    Build subscriber-level modelling features using recharge data
    available on or before the specified cutoff date.
    """
    cutoff = pd.Timestamp(cutoff_date)
    window_start = cutoff - pd.DateOffset(months=6) + pd.Timedelta(days=1)

    subscribers = subscribers.copy()
    recharges = recharges.copy()

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"], errors="coerce"
    )

    # Exclude recharge records after the prediction cutoff.
    available = recharges[
        recharges["recharge_date"].le(cutoff)
    ].copy()

    # Count successful and failed recharges in the last six months.
    six_months = available[
        available["recharge_date"].ge(window_start)
    ]

    counts = (
        six_months
        .groupby(["subscriber_id", "status"])
        .size()
        .unstack(fill_value=0)
    )

    # Find the most recent successful recharge, including older history.
    successful = available[
        available["status"].str.lower().eq("success")
    ]

    last_success = successful.groupby("subscriber_id")[
        "recharge_date"
    ].max()

    subscribers["n_success_6m"] = (
        subscribers["subscriber_id"]
        .map(counts.get("success", pd.Series(dtype=int)))
        .fillna(0)
        .astype(int)
    )

    subscribers["n_failed_6m"] = (
        subscribers["subscriber_id"]
        .map(counts.get("failed", pd.Series(dtype=int)))
        .fillna(0)
        .astype(int)
    )

    subscribers["last_success_date"] = (
        subscribers["subscriber_id"].map(last_success)
    )

    subscribers["recency_days"] = (
        cutoff - subscribers["last_success_date"]
    ).dt.days

    subscribers = subscribers.drop(columns=["last_success_date"])

    return subscribers