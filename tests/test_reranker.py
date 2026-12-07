from app.retrieval.reranker import (
    load_reranker_model,
    rerank_chunks
)

model = load_reranker_model()

query = "Explain reinforcement learning"

retrieved_chunks = [
    {
        "text": "Artificial intelligence allows machines to perform tasks that require human intelligence.",
        "page_number": 1,
        "chunk_index": 0,
        "rrf_score": 0.032
    },
    {
        "text": "Reinforcement learning uses rewards and penalties to train an agent to make decisions.",
        "page_number": 1,
        "chunk_index": 2,
        "rrf_score": 0.030
    },
    {
        "text": "Neural networks consist of interconnected nodes that process information.",
        "page_number": 2,
        "chunk_index": 1,
        "rrf_score": 0.028
    }
]

results = rerank_chunks(
    model=model,
    query=query,
    retrieved_chunks=retrieved_chunks
)

print("\n--- RERANKING RESULTS ---")

for rank, result in enumerate(results, start=1):
    print(f"\nRank: {rank}")
    print(f"Page: {result['page_number']}")
    print(f"Reranker Score: {result['reranker_score']:.4f}")
    print(f"Text: {result['text']}")