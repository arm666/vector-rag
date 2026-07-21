from app.retrieval.hybrid import reciprocal_rank_fusion


def test_single_ranking_preserves_order():
    fused = reciprocal_rank_fusion([["a", "b", "c"]])
    ids = [chunk_id for chunk_id, _ in fused]
    assert ids == ["a", "b", "c"]


def test_agreement_across_rankings_boosts_score():
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "a"], ["b", "c"]])
    ids = [chunk_id for chunk_id, _ in fused]
    # "b" appears in all three rankings near the top, so it should win.
    assert ids[0] == "b"


def test_empty_rankings_returns_empty():
    assert reciprocal_rank_fusion([]) == []
