import fitz


def extract_text_from_pdf(pdf_content: bytes) -> str:
    text_parts = []

    with fitz.open(stream=pdf_content, filetype="pdf") as document:
        for page in document:
            text_parts.append(page.get_text())

    return "\n".join(text_parts).strip()
