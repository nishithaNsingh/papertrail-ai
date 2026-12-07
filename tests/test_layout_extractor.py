
import pymupdf

from app.ingestion.layout_extractor import extract_layout_lines

from app.ingestion.section_extractor import calculate_line_gaps
document = pymupdf.open("research_paper.pdf")

for page_number, page in enumerate(document, start=1):

    lines = extract_layout_lines(page)

    lines = calculate_line_gaps(lines)


    for line in lines:
        print(
            f"Gap: {line['gap_before']:.2f} | "
            f"Text: {line['text'][:70]}"
        )
    print(f"\n========== PAGE {page_number} ==========")

    for line in lines:
        print(
            f"Text: {line['text'][:90]} | "
            f"Size: {line['font_size']:.2f} | "
            f"Bold: {line['is_bold']} | "
            f"Y: {line['y_position']:.2f}"
        )

document.close()
