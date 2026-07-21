from __future__ import annotations

import numpy as np


def mmr(
    query_embedding: np.ndarray,
    candidate_ids: list[str],
    candidate_embeddings: np.ndarray,
    top_k: int,
    lambda_mult: float = 0.5,
) -> list[str]:
    """Maximal Marginal Relevance re-ordering over a candidate set.

    Assumes embeddings are already L2-normalized (cosine similarity == dot product).
    """
    if len(candidate_ids) <= top_k:
        return candidate_ids

    query_sims = candidate_embeddings @ query_embedding
    selected: list[int] = []
    remaining = list(range(len(candidate_ids)))

    while remaining and len(selected) < top_k:
        if not selected:
            best = max(remaining, key=lambda i: query_sims[i])
        else:
            selected_embs = candidate_embeddings[selected]
            best = None
            best_score = -np.inf
            for i in remaining:
                redundancy = np.max(candidate_embeddings[i] @ selected_embs.T)
                score = lambda_mult * query_sims[i] - (1 - lambda_mult) * redundancy
                if score > best_score:
                    best_score = score
                    best = i
        selected.append(best)
        remaining.remove(best)

    return [candidate_ids[i] for i in selected]
