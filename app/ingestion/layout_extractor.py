
def extract_layout_lines(page) -> list[dict]:
    """
    Extract text lines while preserving their font and position information.
    """

    page_data = page.get_text("dict")
    extracted_lines = []

    for block in page_data["blocks"]:

        if "lines" not in block:
            continue

        for line in block["lines"]:

            spans = line["spans"]

            if not spans:
                continue

            text = "".join(
                span["text"] for span in spans
            ).strip()

            if not text:
                continue

            extracted_lines.append({
                "text": text,
                "font_size": max(
                    span["size"] for span in spans
                ),
                "is_bold": any(
                    span["flags"] & 16 for span in spans
                ),
                "y_position": line["bbox"][1],
                "x_position": line["bbox"][0],
                "y_bottom": line["bbox"][3],
                "bbox": line["bbox"]
            })

    return extracted_lines
