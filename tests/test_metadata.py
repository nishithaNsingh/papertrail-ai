
from app.ingestion.pdf_parser import extract_pdf_pages
from app.ingestion.metadata_extractor import extract_document_metadata

pages = extract_pdf_pages("research_paper.pdf")

metadata = extract_document_metadata(pages)

print("\nExtracted Metadata:")
for key, value in metadata.items():
    print(f"{key}: {value}")
