from app.retrieval.embeddings import (
    load_embedding_model,
    generate_embeddings
)

from app.retrieval.chunker import chunk_pages

from app.retrieval.vector_store import (
    create_vector_store,
    add_chunks_to_vector_store
)

from app.retrieval.keyword_search import build_bm25_index

from app.retrieval.hybrid_search import hybrid_search

# 1. Load PDF pages using your existing PDF parser
from app.ingestion.pdf_parser import extract_pdf_pages

pages = extract_pdf_pages("research_paper.pdf")

# 2. Create chunks
chunks = chunk_pages(pages)

# 3. Load embedding model and generate embeddings
model = load_embedding_model()
embedded_chunks = generate_embeddings(model, chunks)

# 4. Initialize ChromaDB
client, collection = create_vector_store()
add_chunks_to_vector_store(collection, embedded_chunks)

# 5. Build BM25 index
bm25 = build_bm25_index(chunks)

# 6. Run hybrid search
query = "Explain reinforcement learning"

results = hybrid_search(
    collection=collection,
    embedding_model=model,
    bm25=bm25,
    chunks=chunks,
    query=query,
    top_k=5
)

# 7. Display results
print("\n--- HYBRID SEARCH RESULTS ---")

for index, result in enumerate(results, start=1):
    print(f"\nRank: {index}")
    print(f"Page: {result['metadata']['page_number'] if 'metadata' in result else result['page_number']}")
    print(f"RRF Score: {result['rrf_score']:.6f}")
    print(f"Text: {result['text'][:250]}")