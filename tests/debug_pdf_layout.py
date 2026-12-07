
import pymupdf

pdf_path = "research_paper.pdf"  # Replace with your PDF path

document = pymupdf.open(pdf_path)

page = document[0]
page_data = page.get_text("dict")

for block in page_data["blocks"]:
    if "lines" not in block:
        continue

    for line in block["lines"]:
        for span in line["spans"]:
            print({
                "text": span["text"],
                "font": span["font"],
                "size": span["size"],
                "flags": span["flags"],
                "bbox": span["bbox"]
            })

document.close()
