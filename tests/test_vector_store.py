
from app.ingestion.pdf_parser import extract_pdf_pages
from app.retrieval.chunker import chunk_pages
from app.retrieval.embeddings import (
    load_embedding_model,
    generate_embeddings
)
from app.retrieval.vector_store import (
    create_vector_store,
    add_chunks_to_vector_store
)

# Extract PDF
pages = extract_pdf_pages("research_paper.pdf")

# Generate chunks
chunks = chunk_pages(pages)

# Generate embeddings
model = load_embedding_model()
embedded_chunks = generate_embeddings(model, chunks)

# Create ChromaDB collection
client, collection = create_vector_store()

# Store chunks
collection = add_chunks_to_vector_store(
    collection,
    embedded_chunks
)

print("\n--- ChromaDB Results ---")
print("Total chunks stored:", collection.count())

# Inspect one stored record
result = collection.get(
    ids=["page_1_chunk_0"],
    include=["documents", "metadatas"]
)

print("Stored text:", result["documents"][0][:150])
print("Stored metadata:", result["metadatas"][0])



# User question
question = "What is machine learning?"

# Convert question into an embedding
query_embedding = model.encode(
    question,
    normalize_embeddings=True
)

# Search ChromaDB
from app.retrieval.vector_store import search_vector_store

results = search_vector_store(
    collection=collection,
    query_embedding=query_embedding,
    top_k=5
)

# Display results
print("\n--- Retrieved Results ---")

for index, result in enumerate(results, start=1):
    print(f"\nResult {index}")
    print("Page:", result["metadata"]["page_number"])
    print("Distance:", round(result["distance"], 4))
    print("Text:", result["text"][:300])
