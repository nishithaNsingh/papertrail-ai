from app.ingestion.pdf_parser import extract_pdf_pages
from app.retrieval.chunker import chunk_pages
from app.retrieval.reranker import retrieve_and_rerank
from app.retrieval.embeddings import (

    load_embedding_model,
    generate_embeddings
)
from app.retrieval.vector_store import (
    create_vector_store,
    add_chunks_to_vector_store
)
from app.retrieval.keyword_search import build_bm25_index
from app.retrieval.reranker import load_reranker_model
from app.retrieval.evaluation import evaluate_single_query
from tests.retrieval_eval_dataset import evaluation_dataset



# 1. Load paper
pages = extract_pdf_pages("research_paper.pdf")
chunks = chunk_pages(pages)

# 2. Load embedding model and generate embeddings
embedding_model = load_embedding_model()
embedded_chunks = generate_embeddings(embedding_model, chunks)

# 3. Create vector store
client, collection = create_vector_store()
add_chunks_to_vector_store(collection, embedded_chunks)

# 4. Build BM25 index
bm25 = build_bm25_index(chunks)

# 5. Load reranker
reranker_model = load_reranker_model()

# 6. Evaluate Q4 — Knowledge-Based Systems

q5 = evaluation_dataset[4]

result = evaluate_single_query(
    collection=collection,
    embedding_model=embedding_model,
    bm25=bm25,
    chunks=chunks,
    reranker_model=reranker_model,
    question=q5["question"],
    
    relevant_chunks=q5["relevant_chunks"],
    top_k=5
)

print("\nEvaluation Result:")
print(result)

print("\nRetrieved Chunk Details:")

for rank, chunk in enumerate(
    retrieve_and_rerank(
        collection=collection,
        embedding_model=embedding_model,
        bm25=bm25,
        chunks=chunks,
        reranker_model=reranker_model,
        query=q5["question"],
        top_k=5
    ),
    start=1
):
    print(f"\nRank: {rank}")
    print(f"Page: {chunk['page_number']}")
    print(f"Chunk: {chunk['chunk_index']}")
    print(f"Reranker Score: {chunk['reranker_score']:.4f}")
    print(chunk["text"])