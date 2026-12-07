
from app.ingestion.pdf_parser import extract_pdf_pages

pages = extract_pdf_pages("research_paper.pdf")

for page in pages:
    print(f"\n{'=' * 20} PAGE {page['page_number']} {'=' * 20}")

    for line in page["text"].splitlines():
        line = line.strip()

        if line:
            print(repr(line))
