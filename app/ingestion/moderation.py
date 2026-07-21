from __future__ import annotations

import re
from dataclasses import dataclass, field

# Lightweight, local, keyword-pattern moderation pass. This is intentionally naive —
# it exists to block obviously unsafe uploads without requiring a network call or a
# heavyweight classifier model. Swap in a proper local classifier later if needed.
_PATTERNS: dict[str, list[str]] = {
    "self_harm": [
        r"\bhow to (?:commit suicide|kill myself)\b",
        r"\bsuicide method[s]?\b",
    ],
    "weapons_explosives": [
        r"\bhow to (?:make|build) a bomb\b",
        r"\bhomemade explosive[s]?\b",
    ],
    "csam": [
        r"\bchild sexual abuse\b",
        r"\bchild porn\w*\b",
    ],
}

_COMPILED = {
    category: [re.compile(p, re.IGNORECASE) for p in patterns]
    for category, patterns in _PATTERNS.items()
}


@dataclass
class ModerationResult:
    flagged: bool
    categories: list[str] = field(default_factory=list)


def moderate_text(text: str) -> ModerationResult:
    hits: list[str] = []
    for category, patterns in _COMPILED.items():
        if any(p.search(text) for p in patterns):
            hits.append(category)
    return ModerationResult(flagged=bool(hits), categories=hits)
