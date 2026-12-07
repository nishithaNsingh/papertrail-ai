
from sentence_transformers import SentenceTransformer


def load_embedding_model():
    """
    Load the BGE-M3 embedding model.
    """

    model = SentenceTransformer("BAAI/bge-m3")

    return model


def generate_embeddings(model, chunks: list[dict]) -> list[dict]:
    """
    Generate vector embeddings for document chunks.
    Preserve the original chunk metadata.
    """

    if not chunks:
        return []

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        batch_size=8,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embedded_chunks = []

    for chunk, embedding in zip(chunks, embeddings):
        embedded_chunks.append({
            **chunk,
            "embedding": embedding
        })

    return embedded_chunks
