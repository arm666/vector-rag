from __future__ import annotations

from langdetect import DetectorFactory, LangDetectException, detect

# Make detection deterministic across runs.
DetectorFactory.seed = 0

_SAMPLE_CHARS = 3000


def detect_language(text: str) -> str:
    sample = text[:_SAMPLE_CHARS].strip()
    if not sample:
        return "unknown"
    try:
        return detect(sample)
    except LangDetectException:
        return "unknown"
