
from sentence_transformers import CrossEncoder

# 1. Load the reranker model
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# 2. Define a question
query = "How does Raseed process financial transaction data?"

# 3. Create sample document chunks
documents = [
    "Raseed uses data ingestion and preprocessing workflows to structure transaction data and generate personalized financial insights.",
    "The project uses React to build a dashboard with charts and multiple tabs.",
    "The system uses FastAPI to expose its AI capabilities through backend APIs.",
    "Raseed generates personalized spending summaries by analyzing financial transaction data."
]

# 4. Create question-document pairs
pairs = [(query, document) for document in documents]

# 5. Calculate relevance scores
scores = reranker.predict(pairs)

# 6. Sort documents by relevance
ranked_results = sorted(
    zip(scores, documents),
    key=lambda x: x[0],
    reverse=True
)

# 7. Display results
print("\n========== RERANKED RESULTS ==========")

for rank, (score, document) in enumerate(ranked_results, start=1):
    print(f"\nRank: {rank}")
    print(f"Score: {score:.4f}")
    print(f"Document: {document}")
