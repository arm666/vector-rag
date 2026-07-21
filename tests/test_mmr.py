import numpy as np

from app.retrieval.mmr import mmr


def test_returns_all_if_fewer_than_top_k():
    ids = ["a", "b"]
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = mmr(np.array([1.0, 0.0]), ids, embeddings, top_k=5)
    assert result == ids


def test_prioritizes_relevance_then_diversity():
    # "a" and "b" are near-duplicates and both close to the query; "c" is orthogonal.
    ids = ["a", "b", "c"]
    embeddings = np.array(
        [
            [1.0, 0.0],
            [0.99, 0.14],
            [0.0, 1.0],
        ]
    )
    query = np.array([1.0, 0.0])
    result = mmr(query, ids, embeddings, top_k=2, lambda_mult=0.3)
    assert result[0] == "a"
    # With diversity weighted more heavily, "c" (orthogonal) should beat near-duplicate "b".
    assert result[1] == "c"
