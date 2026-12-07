from app.ingestion.pdf_parser import extract_pdf_pages
from app.retrieval.chunker import chunk_pages


pages = extract_pdf_pages("research_paper.pdf")

chunks = chunk_pages(pages)

print("Total chunks:", len(chunks))
chunk_lengths = [len(chunk["text"]) for chunk in chunks]
for chunk in chunks[:5]:
    print("\nPage:", chunk["page_number"])
    print("Chunk:", chunk["chunk_index"])
    print("Text:", chunk["text"][:200])


# Keep this outside the loop
chunk_lengths = [len(chunk["text"]) for chunk in chunks]

print("\n--- Chunk Statistics ---")
print("Smallest chunk:", min(chunk_lengths))
print("Largest chunk:", max(chunk_lengths))
print("Average chunk:", sum(chunk_lengths) / len(chunk_lengths))