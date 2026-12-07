
from app.ingestion.pdf_parser import extract_pdf_pages
from app.retrieval.chunker import chunk_pages
from app.retrieval.keyword_search import (
    build_bm25_index,
    search_bm25
)

pages = extract_pdf_pages("research_paper.pdf")
chunks = chunk_pages(pages)

bm25 = build_bm25_index(chunks)

results = search_bm25(
    bm25=bm25,
    chunks=chunks,
    query="Explain Reinforcement Learning",
    top_k=5
)

print("\n--- BM25 Results ---")

for index, result in enumerate(results, start=1):
    print(f"\nResult {index}")
    print("Page:", result["page_number"])
    print("Score:", round(result["score"], 4))
    print("Text:", result["text"][:300])
