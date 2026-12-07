from app.ingestion.pdf_parser import extract_pdf_pages
from app.retrieval.chunker import chunk_pages

pdf_path = "research_paper.pdf"

pages = extract_pdf_pages(pdf_path)
chunks = chunk_pages(pages)

for chunk in chunks:
    print("\n" + "=" * 80)
    print(
        f"Page: {chunk['page_number']} | "
        f"Chunk: {chunk['chunk_index']}"
    )
    print(chunk["text"])