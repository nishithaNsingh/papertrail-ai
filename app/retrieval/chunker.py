from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_pages(pages: list[dict]) -> list[dict]:
    """
    Split extracted PDF pages into smaller overlapping chunks.
    Preserve original page numbers for citations.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []

    for page in pages:

        page_text = page["text"].strip()

        if not page_text:
            continue

        page_chunks = splitter.split_text(page_text)

        for chunk_index, chunk_text in enumerate(page_chunks):

            chunks.append({
                "text": chunk_text,
                "page_number": page["page_number"],
                "chunk_index": chunk_index
            })

    return chunks