import math
from app.retrieval.reranker import retrieve_and_rerank


def precision_at_k(
    retrieved_chunks: list[dict],
    relevant_chunk_ids: set,
    k: int = 5
) -> float:

    if k <= 0:
        raise ValueError("k must be greater than zero")

    top_k_chunks = retrieved_chunks[:k]

    if not top_k_chunks:
        return 0.0

    relevant_count = sum(
        1
        for chunk in top_k_chunks
        if chunk["chunk_id"] in relevant_chunk_ids
    )

    return relevant_count / k


def recall_at_k(
    retrieved_chunks: list[dict],
    relevant_chunk_ids: set,
    k: int = 5
) -> float:

    if k <= 0:
        raise ValueError("k must be greater than zero")

    if not relevant_chunk_ids:
        return 0.0

    top_k_chunks = retrieved_chunks[:k]

    retrieved_relevant_count = sum(
        1
        for chunk in top_k_chunks
        if chunk["chunk_id"] in relevant_chunk_ids
    )

    return retrieved_relevant_count / len(relevant_chunk_ids)



def f1_at_k(
    precision: float,
    recall: float
) -> float:

    if precision < 0 or recall < 0:
        raise ValueError("Precision and recall cannot be negative")

    if precision + recall == 0:
        return 0.0

    return 2 * (
        precision * recall
    ) / (
        precision + recall
    )

def mean_reciprocal_rank(
    retrieved_results: list[list[dict]],
    relevant_chunk_ids: list[set],
    k: int = 5
) -> float:

    if k <= 0:
        raise ValueError("k must be greater than zero")

    if len(retrieved_results) != len(relevant_chunk_ids):
        raise ValueError(
            "Each query must have a corresponding relevant chunk set"
        )

    if not retrieved_results:
        return 0.0

    reciprocal_ranks = []

    for results, relevant_ids in zip(
        retrieved_results,
        relevant_chunk_ids
    ):
        reciprocal_rank = 0.0

        for rank, chunk in enumerate(results[:k], start=1):
            if chunk["chunk_id"] in relevant_ids:
                reciprocal_rank = 1 / rank
                break

        reciprocal_ranks.append(reciprocal_rank)

    return sum(reciprocal_ranks) / len(reciprocal_ranks)



def dcg_at_k(
    relevance_scores: list[int],
    k: int = 5
) -> float:

    if k <= 0:
        raise ValueError("k must be greater than zero")

    top_k_scores = relevance_scores[:k]

    dcg = 0.0

    for index, relevance in enumerate(top_k_scores):
        rank = index + 1

        dcg += relevance / math.log2(rank + 1)

    return dcg



def ndcg_at_k(relevance_scores: list[int], k: int = 5) -> float:
    if k <= 0:
        raise ValueError("k must be greater than zero")

    actual_dcg = dcg_at_k(relevance_scores, k)

    ideal_relevance_scores = sorted(
        relevance_scores,
        reverse=True
    )

    ideal_dcg = dcg_at_k(ideal_relevance_scores, k)

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg



def evaluate_single_query(
    collection,
    embedding_model,
    bm25,
    chunks,
    reranker_model,
    question: str,
    relevant_chunks: list[tuple],
    top_k: int = 5
) -> dict:

    retrieved_results = retrieve_and_rerank(
        collection=collection,
        embedding_model=embedding_model,
        bm25=bm25,
        chunks=chunks,
        reranker_model=reranker_model,
        query=question,
        top_k=top_k
    )

    retrieved_chunk_ids = [
        (chunk["page_number"], chunk["chunk_index"])
        for chunk in retrieved_results
    ]

    relevant_chunk_ids = set(relevant_chunks)

    retrieved_ids = set(retrieved_chunk_ids)

    relevant_retrieved = retrieved_ids.intersection(
        relevant_chunk_ids
    )

    precision = len(relevant_retrieved) / top_k

    recall = (
        len(relevant_retrieved) / len(relevant_chunk_ids)
        if relevant_chunk_ids else 0.0
    )

    return {
        "question": question,
        "retrieved_chunks": retrieved_chunk_ids,
        "relevant_chunks": list(relevant_chunk_ids),
        "relevant_retrieved": list(relevant_retrieved),
        "precision": precision,
        "recall": recall
    }