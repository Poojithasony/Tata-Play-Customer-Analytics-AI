
"""Part D Task 2: Ticket classification using zero-shot and few-shot prompts."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import mock_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from llm_client import call_llm


# Track successful and rate-limited API requests.
request_stats = {"total": 0, "rate_limited": 0}
original_post = mock_llm.post


def counting_post(*args, **kwargs):
    """Count API requests and HTTP 429 responses."""
    response = original_post(*args, **kwargs)
    request_stats["total"] += 1

    if response.status_code == 429:
        request_stats["rate_limited"] += 1

    return response


mock_llm.post = counting_post


def prompt_to_messages(prompt_value):
    """Convert LangChain messages into the format expected by call_llm."""
    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    messages = []

    for message in prompt_value.to_messages():
        messages.append({
            "role": role_mapping[message.type],
            "content": message.content
        })

    return call_llm(messages)


def run_classification(system_prompt, tickets):
    """Run one classification experiment and return predictions and statistics."""

    mock_llm.reset()
    request_stats["total"] = 0
    request_stats["rate_limited"] = 0

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}")
    ])

    chain = prompt | prompt_to_messages | StrOutputParser()

    predictions = []

    for ticket in tickets:
        prediction = chain.invoke({"ticket": ticket})
        predictions.append(prediction.strip())

    return predictions, request_stats.copy()


def evaluate_predictions(name, predictions, true_labels):
    """Calculate valid-label count and classification accuracy."""

    valid_labels = {
        "billing",
        "signal",
        "plan_change",
        "cancellation"
    }

    valid_count = sum(p in valid_labels for p in predictions)
    correct_count = sum(
        p == actual for p, actual in zip(predictions, true_labels)
    )

    accuracy = correct_count / len(true_labels) * 100

    print(f"\n{name}")
    print("Valid labels:", valid_count, "/", len(true_labels))
    print("Correct predictions:", correct_count, "/", len(true_labels))
    print(f"Accuracy: {accuracy:.2f}%")


def main():
    """Run weak, zero-shot and few-shot ticket classification."""

    tickets_df = pd.read_csv("data/raw/tickets.csv")
    examples_df = pd.read_csv("data/raw/few_shot_examples.csv")

    # Remove the four unreadable tickets.
    tickets_df = tickets_df[
        tickets_df["text"].astype(str).str.strip() != "..."
    ].copy()

    print("Readable tickets:", len(tickets_df))
    print("Few-shot examples:", len(examples_df))

    ticket_texts = tickets_df["text"].tolist()
    true_labels = tickets_df["true_category"].tolist()

    # Experiment 1: Weak prompt.
    weak_prompt = "TICKET CLASSIFIER. Classify the ticket."

    weak_predictions, weak_stats = run_classification(
        weak_prompt, ticket_texts
    )

    evaluate_predictions("WEAK PROMPT", weak_predictions, true_labels)
    print("API requests:", weak_stats["total"])
    print("Recovered rate limits:", weak_stats["rate_limited"])

    # Experiment 2: Strong zero-shot prompt.
    strong_prompt = """
TICKET CLASSIFIER

You are an expert customer-support ticket classifier.

Classify the customer ticket into exactly one of these four allowed labels:
billing, signal, plan_change, cancellation.

Return only the label.
Do not provide explanations.
Do not create or use any new labels.
"""

    zero_predictions, zero_stats = run_classification(
        strong_prompt, ticket_texts
    )

    evaluate_predictions(
        "STRONG ZERO-SHOT PROMPT", zero_predictions, true_labels
    )
    print("API requests:", zero_stats["total"])
    print("Recovered rate limits:", zero_stats["rate_limited"])

    # Experiment 3: Strong prompt with 13 few-shot examples.
    examples_text = "\n\n".join(
        f"Ticket: {row.text}\nLabel: {row.label}"
        for row in examples_df.itertuples(index=False)
    )

    few_shot_prompt = strong_prompt + """

Use the following labelled examples to guide your classification.

""" + examples_text

    few_predictions, few_stats = run_classification(
        few_shot_prompt, ticket_texts
    )

    evaluate_predictions(
        "FEW-SHOT PROMPT", few_predictions, true_labels
    )
    print("API requests:", few_stats["total"])
    print("Recovered rate limits:", few_stats["rate_limited"])

    # Save the required classification output.
    results = pd.DataFrame({
        "ticket_id": tickets_df["ticket_id"],
        "true_category": tickets_df["true_category"],
        "zero_shot": zero_predictions,
        "few_shot": few_predictions
    })

    results.to_csv(
        "outputs/ticket_classification.csv",
        index=False
    )

    print("\nSaved: outputs/ticket_classification.csv")

    # Display tickets misclassified by the few-shot prompt.
    incorrect = results[
        results["true_category"] != results["few_shot"]
    ]

    print("\nFEW-SHOT MISCLASSIFICATIONS")
    print(incorrect.to_string(index=False))


if __name__ == "__main__":
    main()
