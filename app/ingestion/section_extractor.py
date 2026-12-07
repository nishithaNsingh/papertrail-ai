
import re


KNOWN_HEADINGS = {
    "abstract",
    "introduction",
    "related work",
    "literature review",
    "methodology",
    "methods",
    "materials and methods",
    "results",
    "discussion",
    "conclusion",
    "future work",
    "references",
    "artificial intelligence methods",
    "applications of ai",
    "some other applications",
}


def is_section_heading(line: str) -> bool:
    """
    Determine whether a line is likely to be a section heading.
    """

    line = line.strip()

    if not line or len(line) > 75:
        return False

    # Ignore URLs and publisher information.
    if re.search(r"https?://|www\.", line, re.IGNORECASE):
        return False

    if line.lower().startswith(
        ("prof.", "dr.", "assistant professor")
    ):
        return False

    if line.startswith(("©", "IJRTI")):
        return False

    # Ignore lines that are only numbers or symbols.
    if not any(char.isalpha() for char in line):
        return False

    # Remove optional numbering.
    clean_line = re.sub(
        r"^\d+(?:\.\d+)*\.?\s+",
        "",
        line
    )

    clean_line = clean_line.rstrip(":-–—").strip()

    if not clean_line:
        return False

    if clean_line.lower() in KNOWN_HEADINGS:
        return True

    words = clean_line.split()

    # Numbered short headings, e.g. 1. AI in Astronomy.
    numbered = bool(
        re.match(r"^\d+(?:\.\d+)*\.?\s+", line)
    )

    if numbered and len(words) <= 8:
        return True

    # Short uppercase headings.
    if clean_line.isupper() and len(words) <= 10:
        return True

    # Headings ending with punctuation.
    if line.endswith((":", "-", "–", "—")) and len(words) <= 10:
        return True

    # Short standalone title-style headings.
    if (
        len(words) <= 5
        and clean_line.istitle()
        and not clean_line.endswith((".", "?", "!"))
    ):
        return True

    return False



def extract_sections(pages: list[dict]) -> list[dict]:
    """
    Extract section headings and their associated content.
    Ignore the paper title and author information before Abstract.
    """

    sections = []
    current_section = None
    started = False

    for page in pages:
        for raw_line in page["text"].splitlines():

            line = re.sub(r"\s+", " ", raw_line).strip()

            if not line or line in {"o", "•", "▪"}:
                continue

            # Ignore page numbers.
            if line.isdigit():
                continue

            # Remove recurring journal headers from body text.
            line = re.sub(
                r"©\s*\d{4}\s+IJRTI.*",
                "",
                line,
                flags=re.IGNORECASE
            ).strip()

            line = re.sub(
                r"IJRTI\d+",
                "",
                line,
                flags=re.IGNORECASE
            ).strip()

            line = re.sub(
                r"International Journal for Research Trends and Innovation.*",
                "",
                line,
                flags=re.IGNORECASE
            ).strip()

            if not line:
                continue

            # Don't treat the paper title or author details as sections.
            if not started:
                if re.match(r"^abstract\b", line, re.IGNORECASE):
                    started = True
                else:
                    continue

            if is_section_heading(line):

                clean_name = re.sub(
                    r"^\d+(?:\.\d+)*\.?\s+",
                    "",
                    line
                ).rstrip(":-–—").strip()

                current_section = {
                    "section_name": clean_name,
                    "content": "",
                    "page_number": page["page_number"]
                }

                sections.append(current_section)

            elif current_section:
                current_section["content"] += line + " "

    for section in sections:
        section["content"] = section["content"].strip()

    return sections


def calculate_line_gaps(lines: list[dict]) -> list[dict]:
    """
    Calculate vertical spacing between consecutive lines.
    """

    for index, line in enumerate(lines):

        if index == 0:
            line["gap_before"] = 0
            continue

        previous_line = lines[index - 1]

        line["gap_before"] = (
            line["y_position"] - previous_line["y_bottom"]
        )

    return lines