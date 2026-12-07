from sentence_transformers import CrossEncoder

from app.retrieval.hybrid_search import hybrid_search

def load_reranker_model():
    """
    Load the BGE reranker model.
    """

    model = CrossEncoder(
        "BAAI/bge-reranker-v2-m3"
    )

    return model

def rerank_chunks(
    model,
    query: str,
    retrieved_chunks: list[dict]
) -> list[dict]:
    """
    Rerank retrieved chunks based on query relevance.
    """

    if not retrieved_chunks:
        return []

    pairs = [
        [query, chunk["text"]]
        for chunk in retrieved_chunks
    ]

    scores = model.predict(pairs)

    reranked_chunks = []

    for chunk, score in zip(retrieved_chunks, scores):
        reranked_chunks.append({
            **chunk,
            "reranker_score": float(score)
        })

    reranked_chunks.sort(
        key=lambda item: item["reranker_score"],
        reverse=True
    )

    return reranked_chunks

def retrieve_and_rerank(
    collection,
    embedding_model,
    bm25,
    chunks: list[dict],
    reranker_model,
    query: str,
    top_k: int = 5
) -> list[dict]:
    """
    Retrieve relevant chunks using hybrid search
    and rerank them using BGE Reranker.
    """

    # 1. Retrieve more candidates than the final top_k
    retrieved_chunks = hybrid_search(
        collection=collection,
        embedding_model=embedding_model,
        bm25=bm25,
        chunks=chunks,
        query=query,
        top_k=20
    )

    # 2. Rerank retrieved chunks
    reranked_chunks = rerank_chunks(
        model=reranker_model,
        query=query,
        retrieved_chunks=retrieved_chunks
    )

    # 3. Return the final top_k chunks
    return reranked_chunks[:top_k]