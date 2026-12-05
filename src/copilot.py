
from pathlib import Path
import sys
import sqlite3
import json
import re
import warnings

import joblib
import pandas as pd
from pydantic import BaseModel, ValidationError, ConfigDict

# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from features import build_feature_table
from llm_client import call_llm

DB_PATH = PROJECT_ROOT / "data" / "tataplay.db"
MODEL_PATH = PROJECT_ROOT / "outputs" / "churn_model.joblib"
PRIORITY_PATH = PROJECT_ROOT / "outputs" / "retention_priority.csv"
SEGMENTS_PATH = PROJECT_ROOT / "outputs" / "segments.csv"
POLICY_PATH = (
    PROJECT_ROOT / "data" / "policies"
    / "retention_offers_policy.txt"
)
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "retention_briefs.jsonl"

CUTOFF_DATE = "2026-03-31"


# --------------------------------------------------
# 2. Pydantic output schema
# --------------------------------------------------

class RetentionBrief(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subscriber_id: str
    risk_band: str
    recommended_action: str
    policy_source: str


# --------------------------------------------------
# 3. Load data and saved model
# --------------------------------------------------

def load_project_data():

    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not PRIORITY_PATH.exists():
        raise FileNotFoundError(
            f"Priority list not found: {PRIORITY_PATH}"
        )

    if not SEGMENTS_PATH.exists():
        raise FileNotFoundError(
            f"Segments file not found: {SEGMENTS_PATH}"
        )

    connection = sqlite3.connect(DB_PATH)

    try:
        subscribers = pd.read_sql_query(
            "SELECT * FROM subscribers", connection
        )

        recharges = pd.read_sql_query(
            "SELECT * FROM recharges", connection
        )
    finally:
        connection.close()

    model = joblib.load(MODEL_PATH)

    priority = pd.read_csv(PRIORITY_PATH)
    segments = pd.read_csv(SEGMENTS_PATH)

    return subscribers, recharges, model, priority, segments


# --------------------------------------------------
# 4. Recalculate subscriber churn probabilities
# --------------------------------------------------

def score_subscribers(subscribers, recharges, model):

    features = build_feature_table(
        subscribers,
        recharges,
        cutoff_date=CUTOFF_DATE
    )

    # Use the exact input columns expected by the saved model.
    model_columns = list(model.feature_names_in_)

    missing_columns = [
        col for col in model_columns
        if col not in features.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing model features: {missing_columns}"
        )

    X = features[model_columns]

    probabilities = model.predict_proba(X)[:, 1]

    scored = features[["subscriber_id"]].copy()
    scored["churn_probability"] = probabilities

    return scored, features


# --------------------------------------------------
# 5. Assign churn risk bands
# --------------------------------------------------

def assign_risk_band(probability):

    if probability >= 0.40:
        return "High"

    elif probability >= 0.20:
        return "Medium"

    return "Low"


# --------------------------------------------------
# 6. Retrieve relevant retention policy
# --------------------------------------------------

def retrieve_retention_policy():

    if not POLICY_PATH.exists():
        raise FileNotFoundError(
            f"Retention policy not found: {POLICY_PATH}"
        )

    policy_text = POLICY_PATH.read_text(
        encoding="utf-8"
    )

    # The retention policy is a single short document.
    # Return it as the grounded policy context.
    return (
        f"[retention_offers_policy.txt]\n"
        f"{policy_text}"
    )


# --------------------------------------------------
# 7. Generate and validate a retention brief
# --------------------------------------------------

def generate_retention_brief(
    subscriber_id,
    risk_band,
    tenure_months,
    failed_recharges,
    policy_context
):

    system_prompt = """
RETENTION BRIEF

You are a customer retention assistant.

Use only the supplied policy context.
Follow the policy rules exactly.
Do not invent discounts, offers, or eligibility.
Return valid JSON only, with these four fields:
subscriber_id, risk_band, recommended_action, policy_source.

The policy source must be the exact policy filename.
If no offer applies, recommend monitoring without an offer.
"""

    user_prompt = f"""
subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {tenure_months}
failed_recharges_6m: {failed_recharges}

POLICY CONTEXT:
{policy_context}
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]

    last_error = None

    for attempt in range(2):

        response = call_llm(
            messages,
            temperature=0.0,
            max_tokens=300
        )

        try:
            # Remove optional Markdown JSON fences.
            cleaned = response.strip()
            cleaned = re.sub(
                r"^```(?:json)?\s*",
                "",
                cleaned,
                flags=re.IGNORECASE
            )
            cleaned = re.sub(
                r"\s*```$",
                "",
                cleaned
            )

            data = json.loads(cleaned)

            brief = RetentionBrief.model_validate(data)

            if brief.subscriber_id != subscriber_id:
                raise ValueError("Subscriber ID mismatch")

            if brief.risk_band != risk_band:
                raise ValueError("Risk band mismatch")

            if brief.policy_source != "retention_offers_policy.txt":
                raise ValueError("Unexpected policy source")

            return brief

        except (
            json.JSONDecodeError,
            ValidationError,
            ValueError
        ) as error:

            last_error = error

            messages.append({
                "role": "assistant",
                "content": response
            })

            messages.append({
                "role": "user",
                "content": (
                    "Your previous response was invalid. "
                    "Return valid JSON with exactly these fields: "
                    "subscriber_id, risk_band, "
                    "recommended_action, policy_source. "
                    "Follow the supplied policy."
                )
            })

    raise ValueError(
        f"Could not validate brief for {subscriber_id}: "
        f"{last_error}"
    )


# --------------------------------------------------
# 8. Build briefs for the 15 priority subscribers
# --------------------------------------------------

def build_brief():

    (
        subscribers,
        recharges,
        model,
        priority,
        segments
    ) = load_project_data()

    scored, features = score_subscribers(
        subscribers,
        recharges,
        model
    )

    policy_context = retrieve_retention_policy()

    # Select the 15 priority subscribers.
    priority_ids = priority["subscriber_id"].tolist()[:15]

    if len(priority_ids) != 15:
        raise ValueError(
            f"Expected 15 priority subscribers, "
            f"found {len(priority_ids)}"
        )

    scored_lookup = scored.set_index("subscriber_id")
    feature_lookup = features.set_index("subscriber_id")
    segment_lookup = segments.set_index("subscriber_id")

    output_records = []

    for subscriber_id in priority_ids:

        if subscriber_id not in scored_lookup.index:
            raise ValueError(
                f"Subscriber not found: {subscriber_id}"
            )

        probability = float(
            scored_lookup.loc[
                subscriber_id, "churn_probability"
            ]
        )

        risk_band = assign_risk_band(probability)

        tenure = int(
            feature_lookup.loc[
                subscriber_id, "tenure_months"
            ]
        )

        failed_recharges = int(
            feature_lookup.loc[
                subscriber_id, "n_failed_6m"
            ]
        )

        closure_value = feature_lookup.loc[
            subscriber_id, "closure_request_logged"
        ]

        closure_requested = (
            str(closure_value).strip().lower()
            in {"yes", "true", "1"}
        )

        segment_name = segment_lookup.loc[
            subscriber_id, "segment_name"
        ]

        brief = generate_retention_brief(
            subscriber_id=subscriber_id,
            risk_band=risk_band,
            tenure_months=tenure,
            failed_recharges=failed_recharges,
            policy_context=policy_context
        )

        # The database has no offer-history table.
        # Eligibility must therefore be checked manually.
        record = brief.model_dump()

        record.update({
            "churn_probability": round(probability, 4),
            "tenure_months": tenure,
            "failed_recharges_6m": failed_recharges,
            "segment_name": segment_name,
            "closure_requested": closure_requested,
            "offer_eligibility": (
                "Manual verification required: "
                "check whether an offer was accepted "
                "within the previous 180 days."
            ),
            "approval_status": "Pending retention desk approval"
        })

        output_records.append(record)

        print(
            f"{subscriber_id} | "
            f"{risk_band} | "
            f"{brief.recommended_action}"
        )

    # Save validated briefs as JSON Lines.
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        for record in output_records:
            file.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )

    # Summary
    summary = pd.DataFrame(output_records)

    print("\nRETENTION COPILOT RESULTS")
    print("Total briefs:", len(summary))

    print("\nRisk band distribution:")
    print(summary["risk_band"].value_counts().to_string())

    print("\nRecommended actions:")
    print(
        summary["recommended_action"]
        .value_counts()
        .to_string()
    )

    print("\nSaved:", OUTPUT_PATH)

    return summary


# --------------------------------------------------
# 9. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    warnings.filterwarnings(
        "ignore",
        category=UserWarning
    )

    build_brief()
