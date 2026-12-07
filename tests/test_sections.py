
from app.ingestion.pdf_parser import extract_pdf_pages
from app.ingestion.section_extractor import extract_sections

pages = extract_pdf_pages("research_paper.pdf")

sections = extract_sections(pages)

for section in sections:
    print("\nSection:", section["section_name"])
    print("Page:", section["page_number"])
    print("Content:", section["content"][:300])
