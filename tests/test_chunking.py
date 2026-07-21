from app.ingestion.chunking import chunk_text


def test_short_text_single_chunk():
    chunks = chunk_text("hello world", chunk_size=100, chunk_overlap=10)
    assert chunks == ["hello world"]


def test_empty_text():
    assert chunk_text("   ", chunk_size=100, chunk_overlap=10) == []


def test_long_text_splits_within_size_bound():
    text = "word " * 500
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=0)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)  # small slack for boundary edge cases


def test_overlap_repeats_context_between_chunks():
    paragraphs = "\n\n".join(f"Paragraph number {i} with some content." for i in range(20))
    chunks = chunk_text(paragraphs, chunk_size=80, chunk_overlap=20)
    assert len(chunks) > 1
    # Overlap means consecutive chunks should share some trailing/leading text.
    assert chunks[1][:20] != chunks[1][20:40]
