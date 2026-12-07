
from rank_bm25 import BM25Okapi


def build_bm25_index(chunks: list[dict]):
    """
    Build a BM25 keyword search index from document chunks.
    """

    if not chunks:
        raise ValueError("No chunks provided")

    tokenized_documents = [
        chunk["text"].lower().split()
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_documents)

    return bm25


def search_bm25(
    bm25,
    chunks: list[dict],
    query: str,
    top_k: int = 5
):
    """
    Search document chunks using BM25 keyword relevance.
    """

    tokenized_query = query.lower().split()

    scores = bm25.get_scores(tokenized_query)

    ranked_indices = scores.argsort()[::-1][:top_k]

    results = []

    for index in ranked_indices:
        if scores[index] <= 0:
            continue

        results.append({
            "text": chunks[index]["text"],
            "page_number": chunks[index]["page_number"],
            "chunk_index": chunks[index]["chunk_index"],
            "score": float(scores[index])
        })

    return results
