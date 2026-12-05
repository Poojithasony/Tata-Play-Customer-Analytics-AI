
"""Part D Task 3: Structured ticket extraction with Pydantic."""

import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import mock_llm

from typing import Literal, Optional
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import (
    PydanticOutputParser,
    StrOutputParser
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from llm_client import call_llm


class TicketRecord(BaseModel):
    """Structured representation of a support ticket."""

    subscriber_id: Optional[str] = None
    category: Literal[
        "billing", "signal", "plan_change", "cancellation", "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


# Configure the Pydantic parser.
parser = PydanticOutputParser(pydantic_object=TicketRecord)

SYSTEM_PROMPT = """
TICKET EXTRACTOR

You are a customer-support ticket information extraction assistant.
Extract the subscriber ID, category, urgency and refund intention.
Use only the information present in the ticket.
Return a JSON object following the required output schema.

{format_instructions}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{ticket}")
]).partial(format_instructions=parser.get_format_instructions())


def prompt_to_messages(prompt_value):
    """Convert LangChain messages into the API message format."""

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    return [
        {
            "role": role_mapping[message.type],
            "content": message.content
        }
        for message in prompt_value.to_messages()
    ]


chain = prompt | prompt_to_messages | StrOutputParser()


# Track API requests and recovered rate limits.
request_stats = {"total": 0, "rate_limited": 0}
original_post = mock_llm.post


def counting_post(*args, **kwargs):
    """Count API requests and rate-limit responses."""

    response = original_post(*args, **kwargs)
    request_stats["total"] += 1

    if response.status_code == 429:
        request_stats["rate_limited"] += 1

    return response


mock_llm.post = counting_post


def extract_ticket(ticket_text):
    """Extract and validate one ticket, retrying failures up to twice."""

    prompt_value = prompt.invoke({"ticket": ticket_text})
    messages = prompt_to_messages(prompt_value)

    first_error_type = None
    last_error = None

    for attempt in range(3):
        if attempt == 0:
            raw_response = call_llm(messages)
        else:
            retry_messages = messages + [
                {
                    "role": "assistant",
                    "content": raw_response
                },
                {
                    "role": "user",
                    "content": (
                        "VALIDATION ERROR: " + str(last_error)
                        + ". Please return corrected JSON only."
                    )
                }
            ]

            raw_response = call_llm(retry_messages)

        try:
            record = parser.parse(raw_response)

            return {
                "data": record.model_dump(),
                "status": "valid",
                "first_error_type": first_error_type,
                "attempts": attempt + 1
            }

        except Exception as error:
            last_error = error

            if attempt == 0:
                error_text = str(error).lower()

                if "invalid json output" in error_text or "json" in error_text:
                    first_error_type = "invalid_json"
                else:
                    first_error_type = "schema_validation"

    return {
        "data": None,
        "status": "manual_review",
        "first_error_type": first_error_type,
        "attempts": 3
    }


def main():
    """Process all tickets and save structured extraction results."""

    tickets_df = pd.read_csv("data/raw/tickets.csv")

    mock_llm.reset()
    request_stats["total"] = 0
    request_stats["rate_limited"] = 0

    results = []

    for row in tickets_df.itertuples(index=False):
        result = extract_ticket(str(row.text))

        output = {
    "ticket_id": row.ticket_id,
    **(result["data"] if result["data"] is not None else {}),
    "status": result["status"],
    "attempts": result["attempts"],
    "first_error_type": result["first_error_type"]
}

        if result["status"] == "manual_review":
            output["manual_review"] = True

        results.append(output)

    output_path = Path("outputs/ticket_extractions.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    valid_results = [
        item for item in results if item["status"] == "valid"
    ]

    manual_results = [
        item for item in results if item["status"] == "manual_review"
    ]

    first_attempt_errors = [
        item for item in results if item["attempts"] > 1
    ]

    invalid_json_count = sum(
        item["first_error_type"] == "invalid_json"
        for item in results if item["attempts"] > 1
    )

    schema_error_count = sum(
        item["first_error_type"] == "schema_validation"
        for item in results if item["attempts"] > 1
    )

    print("\nTICKET EXTRACTION RESULTS")
    print("Total tickets:", len(results))
    print("Valid extractions:", len(valid_results))
    print("Manual review:", len(manual_results))
    print("First-attempt errors:", len(first_attempt_errors))
    print("Invalid JSON errors:", invalid_json_count)
    print("Schema validation errors:", schema_error_count)
    print("Recovered rate limits:", request_stats["rate_limited"])
    print("Total API requests:", request_stats["total"])

    print("\nREFUND AND SUBSCRIBER SUMMARY")

    refund_count = sum(
        item.get("wants_refund") is True
        for item in valid_results
    )

    missing_subscriber_count = sum(
        item.get("subscriber_id") is None
        for item in valid_results
    )

    print("Wants refund:", refund_count)
    print("Missing subscriber ID:", missing_subscriber_count)

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()

