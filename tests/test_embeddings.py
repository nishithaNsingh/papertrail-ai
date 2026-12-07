
from app.ingestion.pdf_parser import extract_pdf_pages
from app.retrieval.chunker import chunk_pages
from app.retrieval.embeddings import (
    load_embedding_model,
    generate_embeddings
)

pages = extract_pdf_pages("research_paper.pdf")
chunks = chunk_pages(pages)

model = load_embedding_model()

embedded_chunks = generate_embeddings(model, chunks)

print("\nTotal embedded chunks:", len(embedded_chunks))
print("Embedding dimensions:", len(embedded_chunks[0]["embedding"]))
print("Page number:", embedded_chunks[0]["page_number"])
print("Chunk index:", embedded_chunks[0]["chunk_index"])
