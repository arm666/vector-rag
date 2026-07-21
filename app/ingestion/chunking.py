from __future__ import annotations

_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _split_on(text: str, separator: str) -> list[str]:
    if separator == "":
        return list(text)
    return text.split(separator)


def _recursive_split(text: str, separators: list[str], chunk_size: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    if not separators:
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    separator, *rest = separators
    pieces = _split_on(text, separator)

    chunks: list[str] = []
    buffer = ""
    for piece in pieces:
        candidate = buffer + separator + piece if buffer else piece
        if len(candidate) <= chunk_size:
            buffer = candidate
        else:
            if buffer.strip():
                chunks.append(buffer)
            if len(piece) > chunk_size:
                chunks.extend(_recursive_split(piece, rest, chunk_size))
                buffer = ""
            else:
                buffer = piece
    if buffer.strip():
        chunks.append(buffer)
    return chunks


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if not text.strip():
        return []

    raw_chunks = _recursive_split(text, _SEPARATORS, chunk_size)

    if chunk_overlap <= 0 or len(raw_chunks) <= 1:
        return [c.strip() for c in raw_chunks if c.strip()]

    overlapped: list[str] = []
    for i, chunk in enumerate(raw_chunks):
        if i == 0:
            overlapped.append(chunk)
            continue
        prev_tail = raw_chunks[i - 1][-chunk_overlap:]
        overlapped.append((prev_tail + chunk).strip())

    return [c.strip() for c in overlapped if c.strip()]
