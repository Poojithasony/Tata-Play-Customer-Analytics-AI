
"""Part D Task 4: RAG pipeline."""

from pathlib import Path
import sys
import re

import chromadb
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

# Allow importing llm_client.py from the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from llm_client import call_llm


# --------------------------------------------------
# 1. Policy document configuration
# --------------------------------------------------

POLICY_DIR = PROJECT_ROOT / "data" / "policies"

policy_files = [
    "cancellation_policy.txt",
    "plan_change_policy.txt",
    "recharge_and_refund_policy.txt",
    "retention_offers_policy.txt",
    "technical_support_policy.txt",
]


# --------------------------------------------------
# 2. Text chunking
# --------------------------------------------------

def chunk_text(text, chunk_size=400, overlap=60):
    """Split text into sentence-based chunks with overlap."""

    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    chunks = []
    current = []

    for sentence in sentences:
        candidate = " ".join(current + [sentence])

        if current and len(candidate) > chunk_size:
            chunks.append(" ".join(current))

            # Retain previous complete sentences as overlap
            overlap_sentences = []
            overlap_length = 0

            for previous in reversed(current):
                if overlap_length + len(previous) + 1 > overlap:
                    break

                overlap_sentences.insert(0, previous)
                overlap_length += len(previous) + 1

            current = overlap_sentences

        current.append(sentence)

    if current:
        chunks.append(" ".join(current))

    return chunks


# --------------------------------------------------
# 3. Load and chunk policy documents
# --------------------------------------------------
def load_policy_documents(chunk_size=400, overlap=60):
    """Load policy files and split them into configurable chunks."""

    documents = []

    for filename in policy_files:
        file_path = POLICY_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Policy file not found: {file_path}"
            )

        text = file_path.read_text(encoding="utf-8")
        chunks = chunk_text(
            text,
            chunk_size=chunk_size,
            overlap=overlap
        )

        for chunk_number, chunk in enumerate(chunks, start=1):
            documents.append({
                "source": filename,
                "chunk_number": chunk_number,
                "text": chunk
            })

    return documents

# --------------------------------------------------
# 4. Build Chroma vector database
# --------------------------------------------------
def build_vector_database(documents, collection_name="tata_play_policies"):
    """Create an in-memory Chroma collection."""

    client = chromadb.Client()

    embedding_function = ONNXMiniLM_L6_V2()

    collection = client.create_collection(
        name=collection_name,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        ids=[
            f"{doc['source']}_{doc['chunk_number']}"
            for doc in documents
        ],
        documents=[
            doc["text"] for doc in documents
        ],
        metadatas=[
            {
                "source": doc["source"],
                "chunk_number": doc["chunk_number"]
            }
            for doc in documents
        ]
    )

    return collection

# --------------------------------------------------
# 5. Retrieve relevant policy chunks
# --------------------------------------------------

def retrieve_policy(collection, question, top_k=3):
    """Retrieve the most relevant policy chunks."""

    results = collection.query(
        query_texts=[question],
        n_results=top_k
    )

    retrieved_documents = []

    for i in range(len(results["documents"][0])):
        distance = results["distances"][0][i]

        retrieved_documents.append({
            "source": results["metadatas"][0][i]["source"],
            "chunk_number": results["metadatas"][0][i]["chunk_number"],
            "similarity": round(1 - distance, 4),
            "text": results["documents"][0][i]
        })

    return retrieved_documents

# --------------------------------------------------
# 6. Generate grounded policy answers
# --------------------------------------------------

def answer_question(collection, question, threshold=0.32):
    """Answer using retrieved policy context and a similarity threshold."""

    retrieved = retrieve_policy(
        collection,
        question,
        top_k=3
    )

    if not retrieved:
        return "I don't have enough information to answer that.", []

    best_similarity = retrieved[0]["similarity"]

    # Reject questions with insufficient retrieval similarity
    if best_similarity < threshold:
        return "I don't have enough information to answer that.", []

    context_parts = []

    for item in retrieved:
        context_parts.append(
            f"[{item['source']}]\n{item['text']}"
        )

    context = "\n\n".join(context_parts)

    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT. Answer using only the policy context "
                "provided. If the context does not contain enough information, "
                "say: I don't have enough information to answer that."
            )
        },
        {
            "role": "user",
            "content": (
                f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"
            )
        }
    ]

    answer = call_llm(messages)

    sources = list(dict.fromkeys(
        item["source"] for item in retrieved
    ))

    return answer, sources


def answer_question_ungrounded(question):
    """Generate an answer without retrieving policy context."""

    messages = [
        {
            "role": "system",
            "content": "POLICY ASSISTANT. Answer the question."
        },
        {
            "role": "user",
            "content": question
        }
    ]

    return call_llm(messages)


# --------------------------------------------------
# 7. Retrieval evaluation
# --------------------------------------------------

def evaluate_retrieval(collection):
    """Evaluate retrieval and compare grounded and ungrounded answers."""

    import pandas as pd

    eval_path = PROJECT_ROOT / "data" / "raw" / "policy_eval.csv"
    eval_df = pd.read_csv(eval_path)

    results = []

    for _, row in eval_df.iterrows():

        question = row["question"]
        expected_file = row["expected_file"]
        expected_fact = str(row["expected_fact"]).lower()

        # Retrieve relevant policy chunks
        retrieved = retrieve_policy(
            collection,
            question,
            top_k=3
        )

        retrieved_sources = [
            item["source"] for item in retrieved
        ]

        retrieved_text = " ".join(
            item["text"] for item in retrieved
        ).lower()

        # Check whether the expected fact appears in top 3
        hit_at_3 = (
            expected_file in retrieved_sources
            and expected_fact in retrieved_text
        )

        # Generate grounded answer
        grounded_answer, _ = answer_question(
            collection,
            question
        )

        # Generate ungrounded answer without policy context
        ungrounded_answer = answer_question_ungrounded(
            question
        )

        results.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": (
                retrieved[0]["source"] if retrieved else None
            ),
            "top1_similarity": (
                retrieved[0]["similarity"] if retrieved else None
            ),
            "hit_at_3": hit_at_3,
            "grounded_answer": grounded_answer,
            "ungrounded_answer": ungrounded_answer
        })

    results_df = pd.DataFrame(results)

    output_path = PROJECT_ROOT / "outputs" / "rag_eval.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(output_path, index=False)

    print("\nRAG EVALUATION")
    print("Total questions:", len(results_df))
    print("Top-3 hits:", results_df["hit_at_3"].sum())

    print("\nGROUNDED VS UNGROUNDED ANSWERS")
    print("Grounded answers generated:", len(results_df))
    print("Ungrounded answers generated:", len(results_df))

    print("\nSaved:", output_path)

    return results_df

def compare_chunking_strategies():
    """Compare retrieval performance for two chunking configurations."""

    import pandas as pd

    eval_path = PROJECT_ROOT / "data" / "raw" / "policy_eval.csv"
    eval_df = pd.read_csv(eval_path)

    configurations = [
        {"chunk_size": 400, "overlap": 60},
        {"chunk_size": 200, "overlap": 30}
    ]

    comparison_results = []

    for config in configurations:

        chunk_size = config["chunk_size"]
        overlap = config["overlap"]

        print(f"\nTesting chunk size={chunk_size}, overlap={overlap}")

        documents = load_policy_documents(
            chunk_size=chunk_size,
            overlap=overlap
        )

        collection = build_vector_database(
    documents,
    collection_name=f"policies_{chunk_size}_{overlap}"
)

        top3_hits = 0
        answerable_questions = 0
        grounded_correct = 0

        for _, row in eval_df.iterrows():

            question = row["question"]
            expected_file = row["expected_file"]
            expected_fact = str(row["expected_fact"]).lower()

            retrieved = retrieve_policy(
                collection,
                question,
                top_k=3
            )

            retrieved_sources = [
                item["source"] for item in retrieved
            ]

            retrieved_text = " ".join(
                item["text"] for item in retrieved
            ).lower()

            hit_at_3 = (
                pd.notna(expected_file)
                and expected_file in retrieved_sources
                and expected_fact in retrieved_text
            )

            if hit_at_3:
                top3_hits += 1

            if pd.notna(expected_file):
                answerable_questions += 1

                answer, _ = answer_question(
                    collection,
                    question
                )

                if expected_fact in answer.lower():
                    grounded_correct += 1

        comparison_results.append({
            "chunk_size": chunk_size,
            "overlap": overlap,
            "total_chunks": len(documents),
            "top3_hits": top3_hits,
            "answerable_questions": answerable_questions,
            "grounded_exact_fact_matches": grounded_correct
        })

        print("Total chunks:", len(documents))
        print("Top-3 retrieval hits:", top3_hits)
        print("Answerable questions:", answerable_questions)
        print("Grounded exact fact matches:", grounded_correct)

    results_df = pd.DataFrame(comparison_results)

    output_path = PROJECT_ROOT / "outputs" / "chunking_comparison.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(output_path, index=False)

    print("\nCHUNKING COMPARISON")
    print(results_df.to_string(index=False))
    print("\nSaved:", output_path)

    return results_df


# --------------------------------------------------
# 8. Main execution
# --------------------------------------------------

def main():

    documents = load_policy_documents(
    chunk_size=400,
    overlap=60
)

    print("Policy documents:", len(policy_files))
    print("Total chunks:", len(documents))

    collection = build_vector_database(documents)

    print("\nCHROMA DATABASE RESULTS")
    print("Stored chunks:", collection.count())
    print("Distance metric: cosine")

    question = "What are the conditions for getting a refund?"

    retrieved = retrieve_policy(
        collection,
        question,
        top_k=3
    )

    print("\nRETRIEVAL RESULTS")
    print("Question:", question)

    for i, result in enumerate(retrieved, start=1):
        print(f"\nResult {i}")
        print("Source:", result["source"])
        print("Chunk:", result["chunk_number"])
        print("Similarity:", result["similarity"])
        print("Text:", result["text"])

    # Evaluate all 16 policy questions
    evaluate_retrieval(collection)

    # Test grounded answer generation
    print("\nGROUNDED ANSWER TEST")

    test_questions = [
        "I paid cash at a shop and need my money returned. How long does that take?",
        "Is international roaming available on the mobile app?"
    ]

    for question in test_questions:

        answer, sources = answer_question(
            collection,
            question
        )

        print("\nQuestion:", question)
        print("Answer:", answer)
        print("Sources:", sources)

    # Compare chunking strategies
    compare_chunking_strategies()


if __name__ == "__main__":
    main()
