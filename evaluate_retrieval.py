
from hybrid import (
    vector_search,
    bm25_search,
    hybrid_search,
    hybrid_rerank_search,
    get_documents
)

from evaluation_dataset import (
    DOCUMENT_ID,
    EVALUATION_QUESTIONS
)


# Number of final results to evaluate
TOP_K = 3


# Identify the actual relevant chunks using text anchors
def get_relevant_chunks(test, all_documents):

    anchors = test["relevant_content"]

    relevant_chunks = set()

    for index, doc in enumerate(all_documents):

        for anchor in anchors:

            if anchor.lower() in doc.page_content.lower():
                relevant_chunks.add(index)

    return relevant_chunks


# Calculate retrieval metrics
def calculate_metrics(results, relevant_chunks, all_documents):

    retrieved_indices = []

    for result in results:

        for index, original_doc in enumerate(all_documents):

            if result.page_content == original_doc.page_content:

                retrieved_indices.append(index)
                break

    relevant_retrieved = sum(
        1 for index in retrieved_indices
        if index in relevant_chunks
    )

    # Precision@K
    precision = relevant_retrieved / TOP_K

    # Recall@K
    recall = (
        relevant_retrieved / len(relevant_chunks)
        if relevant_chunks else 0
    )

    # Reciprocal Rank
    reciprocal_rank = 0

    for rank, index in enumerate(retrieved_indices, start=1):

        if index in relevant_chunks:
            reciprocal_rank = 1 / rank
            break

    return precision, recall, reciprocal_rank


def evaluate_retrieval():

    # Load all chunks from the selected resume
    all_documents = get_documents(DOCUMENT_ID)

    if not all_documents:
        print("No documents found for evaluation.")
        return

    print("\nTotal document chunks:", len(all_documents))

    retrieval_methods = {
        "Vector Search": vector_search,
        "BM25 Search": bm25_search,
        "Hybrid Search": hybrid_search,
        "Hybrid + Reranking": hybrid_rerank_search
    }

    # Store metrics for calculating averages
    overall_metrics = {
        method: {
            "precision": [],
            "recall": [],
            "mrr": []
        }
        for method in retrieval_methods
    }

    for test_number, test in enumerate(
        EVALUATION_QUESTIONS,
        start=1
    ):

        query = test["question"]

        relevant_chunks = get_relevant_chunks(
            test,
            all_documents
        )

        print("\n" + "=" * 80)
        print(f"TEST {test_number}: {query}")
        print("=" * 80)

        print("Relevant chunk numbers:", [
            index + 1 for index in sorted(relevant_chunks)
        ])

        if not relevant_chunks:
            print("WARNING: No relevant chunks found. Check the text anchors.")
            continue

        for method_name, search_function in retrieval_methods.items():

            if method_name == "Hybrid + Reranking":

                results = search_function(
                    query,
                    retrieve_k=20,
                    top_n=TOP_K,
                    document_id=DOCUMENT_ID
                )

            else:

                results = search_function(
                    query,
                    k=TOP_K,
                    document_id=DOCUMENT_ID
                )

            precision, recall, mrr = calculate_metrics(
                results,
                relevant_chunks,
                all_documents
            )

            overall_metrics[method_name]["precision"].append(precision)
            overall_metrics[method_name]["recall"].append(recall)
            overall_metrics[method_name]["mrr"].append(mrr)

            print("\nMethod:", method_name)
            print("Retrieved chunks:", len(results))

            for rank, doc in enumerate(results, start=1):

                print(
                    f"  Rank {rank} | Page:",
                    doc.metadata.get("page_label", "Unknown")
                )

                print(
                    "  Content:",
                    doc.page_content[:150].replace("\n", " ")
                )

            print(f"Precision@{TOP_K}: {precision:.2f}")
            print(f"Recall@{TOP_K}:    {recall:.2f}")
            print(f"MRR:               {mrr:.2f}")

    # Print final average metrics
    print("\n" + "=" * 80)
    print("FINAL RETRIEVAL EVALUATION")
    print("=" * 80)

    print(
        f"\n{'Method':<25}"
        f"{'Precision@3':<15}"
        f"{'Recall@3':<15}"
        f"{'MRR':<10}"
    )

    print("-" * 65)

    for method_name, metrics in overall_metrics.items():

        if not metrics["precision"]:
            continue

        avg_precision = sum(metrics["precision"]) / len(metrics["precision"])
        avg_recall = sum(metrics["recall"]) / len(metrics["recall"])
        avg_mrr = sum(metrics["mrr"]) / len(metrics["mrr"])

        print(
            f"{method_name:<25}"
            f"{avg_precision:<15.2f}"
            f"{avg_recall:<15.2f}"
            f"{avg_mrr:<10.2f}"
        )

    print("\nEvaluation completed.")


if __name__ == "__main__":
    evaluate_retrieval()
