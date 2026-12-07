
import pymupdf


def extract_pdf_pages(pdf_path: str) -> list[dict]:
    """
    Extract text from every page of a PDF.

    Args:
        pdf_path: Path to the uploaded PDF.

    Returns:
        List containing page numbers and extracted text.
    """

    document = pymupdf.open(pdf_path)

    pages = []

    for page_index, page in enumerate(document):

        text = page.get_text("text")

        pages.append({
            "page_number": page_index + 1,
            "text": text
        })

    document.close()

    return pages
