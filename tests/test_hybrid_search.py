
from app.retrieval.hybrid_search import calculate_rrf_scores


dense_results = [
    {"page_number": 1, "chunk_index": 0},
    {"page_number": 1, "chunk_index": 2},
    {"page_number": 2, "chunk_index": 1}
]

bm25_results = [
    {"page_number": 1, "chunk_index": 2},
    {"page_number": 1, "chunk_index": 0},
    {"page_number": 3, "chunk_index": 1}
]

rrf_scores = calculate_rrf_scores(
    ranked_results=[dense_results, bm25_results]
)

ranked_chunks = sorted(
    rrf_scores.items(),
    key=lambda item: item[1],
    reverse=True
)

print("\n--- RRF Results ---")

for chunk, score in ranked_chunks:
    print("Chunk:", chunk)
    print("RRF Score:", round(score, 6))


from app.retrieval.hybrid_search import (
    calculate_rrf_scores,
    merge_ranked_results
)

dense_results = [
    {
        "page_number": 1,
        "chunk_index": 0,
        "text": "Machine learning is a subset of AI."
    },
    {
        "page_number": 1,
        "chunk_index": 2,
        "text": "Reinforcement learning uses rewards."
    }
]

bm25_results = [
    {
        "page_number": 1,
        "chunk_index": 2,
        "text": "Reinforcement learning uses rewards."
    },
    {
        "page_number": 2,
        "chunk_index": 1,
        "text": "Deep learning uses neural networks."
    }
]

ranked_results = [dense_results, bm25_results]

rrf_scores = calculate_rrf_scores(ranked_results)

final_results = merge_ranked_results(
    ranked_results,
    rrf_scores
)

for result in final_results:
    print(
        result["page_number"],
        result["chunk_index"],
        round(result["rrf_score"], 6),
        result["text"]
    )