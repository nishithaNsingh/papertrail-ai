
from app.ingestion.pdf_parser import extract_pdf_pages

pages = extract_pdf_pages("research_paper.pdf")

print("Total pages:", len(pages))

for page in pages[:2]:
    print("\nPage:", page["page_number"])
    print(page["text"][:500])
