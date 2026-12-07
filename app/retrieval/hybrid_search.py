
from app.retrieval.vector_store import search_vector_store
from app.retrieval.keyword_search import search_bm25

def calculate_rrf_scores(
    ranked_results: list[list[dict]],
    k: int = 60
) -> dict:
    """
    Calculate Reciprocal Rank Fusion scores
    across multiple ranked retrieval result lists.
    """

    rrf_scores = {}

    for results in ranked_results:

        for rank, result in enumerate(results, start=1):

            chunk_key = (
                result["page_number"],
                result["chunk_index"]
            )

            score = 1 / (k + rank)

            rrf_scores[chunk_key] = (
                rrf_scores.get(chunk_key, 0) + score
            )

    return rrf_scores


def merge_ranked_results(
    ranked_results: list[list[dict]],
    rrf_scores: dict
) -> list[dict]:
    """
    Merge retrieval results using their RRF scores.
    """

    merged_chunks = {}

    for results in ranked_results:
        for result in results:

            chunk_key = (
                result["page_number"],
                result["chunk_index"]
            )

            if chunk_key not in merged_chunks:
                merged_chunks[chunk_key] = result

    final_results = []

    for chunk_key, chunk in merged_chunks.items():
        final_results.append({
            **chunk,
            "rrf_score": rrf_scores[chunk_key]
        })

    final_results.sort(
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    return final_results

def hybrid_search(
    collection,
    embedding_model,
    bm25,
    chunks: list[dict],
    query: str,
    top_k: int = 5
) -> list[dict]:
    """
    Perform hybrid retrieval using dense search and BM25.
    """

    # 1. Generate embedding for the user query
    query_embedding = embedding_model.encode(
        query,
        normalize_embeddings=True
    )

    # 2. Perform semantic search
    dense_results = search_vector_store(
        collection,
        query_embedding,
        top_k=top_k
    )

    # 3. Perform keyword search
    bm25_results = search_bm25(
        bm25,
        chunks,
        query,
        top_k=top_k
    )

    # 4. Calculate RRF scores
    ranked_results = [dense_results, bm25_results]

    rrf_scores = calculate_rrf_scores(ranked_results)

    # 5. Merge and rank results
    final_results = merge_ranked_results(
        ranked_results,
        rrf_scores
    )

    return final_results[:top_k]