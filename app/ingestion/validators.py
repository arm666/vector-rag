from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import filetype

from app.core.config import settings

# Magic-byte signatures we accept for each allowed extension.
# .txt has no reliable magic number, so it's accepted if it decodes as text.
_PDF_MAGIC = b"%PDF-"


class ValidationError(ValueError):
    pass


@dataclass
class ValidatedFile:
    filename: str
    extension: str
    content: bytes


def validate_upload(filename: str, content: bytes) -> ValidatedFile:
    if not filename:
        raise ValidationError("Filename is missing.")

    extension = Path(filename).suffix.lower()
    if extension not in settings.allowed_extensions:
        allowed = ", ".join(settings.allowed_extensions)
        raise ValidationError(f"Unsupported file type '{extension}'. Allowed: {allowed}")

    if not content:
        raise ValidationError("Uploaded file is empty.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise ValidationError(f"File exceeds max upload size of {settings.max_upload_mb} MB.")

    if extension == ".pdf":
        if not content.startswith(_PDF_MAGIC):
            kind = filetype.guess(content)
            mime = kind.mime if kind else "unknown"
            raise ValidationError(f"File claims to be PDF but content type looks like '{mime}'.")
    elif extension == ".txt":
        try:
            content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValidationError("Text file is not valid UTF-8.") from exc

    return ValidatedFile(filename=filename, extension=extension, content=content)
