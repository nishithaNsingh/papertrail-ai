
import re


def extract_document_metadata(pages: list[dict]) -> dict:
    """
    Extract basic research paper metadata from extracted PDF pages.

    Args:
        pages: List of dictionaries containing page numbers and text.

    Returns:
        Dictionary containing title, authors, year, abstract and page count.
    """

    if not pages:
        raise ValueError("No pages provided")

    first_page_text = pages[0]["text"]

    # Extract title (initial heuristic: first substantial uppercase line)
    lines = [line.strip() for line in first_page_text.splitlines() if line.strip()]

    title = None

    for line in lines:
        if (
            len(line) > 15
            and line.isupper()
            and not line.startswith(("ISSN", "IJRTI"))
            and "RESEARCH PAPER" in line
        ):
            title = line
            break

    # Extract publication year
    year_match = re.search(r"\b(19|20)\d{2}\b", first_page_text)
    year = int(year_match.group()) if year_match else None

    # Extract author (initial heuristic)
    authors = []

    for index, line in enumerate(lines):
        if line.startswith(("ABSTRACT", "INTRODUCTION")):
            break

        if (
            line.lower().startswith(("prof.", "dr."))
            or index > 0 and line.istitle() and len(line.split()) <= 5
        ):
            authors.append(line)

    # Extract abstract
    abstract_match = re.search(
        r"ABSTRACT\s*[-:]?\s*(.*?)(?=\n\s*(?:KEYWORDS|1\.?\s*INTRODUCTION|INTRODUCTION)\b)",
        first_page_text,
        re.IGNORECASE | re.DOTALL
    )

    abstract = abstract_match.group(1).strip() if abstract_match else None

    return {
        "title": title,
        "authors": authors,
        "year": year,
        "abstract": abstract,
        "total_pages": len(pages)
    }
