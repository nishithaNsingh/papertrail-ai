
import chromadb


def create_vector_store():
    """
    Create an in-memory ChromaDB client and collection.
    """

    client = chromadb.EphemeralClient()

    collection = client.create_collection(
        name="papertrail_documents",
        metadata={"hnsw:space": "cosine"}
    )

    return client, collection


def add_chunks_to_vector_store(collection, embedded_chunks: list[dict]):
    """
    Add embedded document chunks to a ChromaDB collection.
    """

    if not embedded_chunks:
        raise ValueError("No embedded chunks provided")

    ids = [
        f"page_{chunk['page_number']}_chunk_{chunk['chunk_index']}"
        for chunk in embedded_chunks
    ]

    documents = [
        chunk["text"] for chunk in embedded_chunks
    ]

    embeddings = [
        chunk["embedding"].tolist()
        if hasattr(chunk["embedding"], "tolist")
        else chunk["embedding"]
        for chunk in embedded_chunks
    ]

    metadatas = [
        {
            "page_number": chunk["page_number"],
            "chunk_index": chunk["chunk_index"]
        }
        for chunk in embedded_chunks
    ]

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return collection


def search_vector_store(
    collection,
    query_embedding,
    top_k: int = 5
):
    """
    Retrieve the most relevant chunks from ChromaDB.
    """

    results = collection.query(
        query_embeddings=[
            query_embedding.tolist()
            if hasattr(query_embedding, "tolist")
            else query_embedding
        ],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    retrieved_chunks = []

    for index in range(len(results["ids"][0])):
        metadata = results["metadatas"][0][index]

        retrieved_chunks.append({
        "text": results["documents"][0][index],
        "page_number": metadata["page_number"],
        "chunk_index": metadata["chunk_index"],
        "metadata": metadata,
        "distance": results["distances"][0][index]
    })

    return retrieved_chunks
