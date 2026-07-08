"""_media_matches — scout_corpus's per-media grouping of the reranked hit pool."""

from api.services.agent.video_retrieval_tools import _media_matches


def _hit(media_id: str, start: float, snippet: str = "s") -> dict:
    return {
        "media_id": media_id,
        "start_sec": start,
        "end_sec": start + 10.0,
        "score": 0.0,
        "snippet": snippet,
    }


MEDIA = {
    "ufc": {"id": "ufc", "title": "UFC FINAL.mp4"},
    "beast": {"id": "beast", "title": "MrBeast nuclear bunker.mp4"},
}


def test_best_hit_per_media_is_first_ranked_occurrence():
    pool = [_hit("ufc", 930.0, "ko"), _hit("beast", 968.0, "slip"), _hit("ufc", 100.0, "intro")]
    rows = _media_matches(pool, MEDIA)
    assert [r["media_id"] for r in rows] == ["ufc", "beast"]
    assert rows[0]["start_sec"] == 930.0  # rank-1 hit kept, not the later one
    assert rows[0]["snippet"] == "ko"


def test_pool_hits_counts_density():
    pool = [_hit("ufc", 1.0), _hit("ufc", 2.0), _hit("ufc", 3.0), _hit("beast", 4.0)]
    rows = _media_matches(pool, MEDIA)
    assert rows[0] == {**rows[0], "media_id": "ufc", "pool_hits": 3}
    assert rows[1]["pool_hits"] == 1


def test_order_is_by_best_rank_not_density():
    # beast appears first (rank 1) even though ufc has more total hits.
    pool = [_hit("beast", 4.0), _hit("ufc", 1.0), _hit("ufc", 2.0), _hit("ufc", 3.0)]
    rows = _media_matches(pool, MEDIA)
    assert [r["media_id"] for r in rows] == ["beast", "ufc"]


def test_titles_resolved_and_unknown_media_tolerated():
    pool = [_hit("ufc", 1.0), _hit("ghost", 2.0)]
    rows = _media_matches(pool, MEDIA)
    assert rows[0]["title"] == "UFC FINAL.mp4"
    assert rows[1]["title"] is None  # not in scope map — row still present


def test_snippet_truncated_to_150():
    pool = [_hit("ufc", 1.0, "x" * 500)]
    rows = _media_matches(pool, MEDIA)
    assert len(rows[0]["snippet"]) == 150


def test_empty_pool():
    assert _media_matches([], MEDIA) == []
