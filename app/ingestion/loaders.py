from __future__ import annotations

import io

from pypdf import PdfReader


class LoadError(ValueError):
    pass


def load_pdf(content: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(content))
    except Exception as exc:
        raise LoadError(f"Could not parse PDF: {exc}") from exc

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise LoadError("PDF is password-protected.") from exc

    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text)

    if not pages:
        raise LoadError("No extractable text found in PDF (it may be scanned/image-only).")

    return "\n\n".join(pages)


def load_txt(content: bytes) -> str:
    return content.decode("utf-8")


def load_document(extension: str, content: bytes) -> str:
    if extension == ".pdf":
        return load_pdf(content)
    if extension == ".txt":
        return load_txt(content)
    raise LoadError(f"No loader registered for extension '{extension}'.")
