import numpy as np
import pytest

from src.config import SETTINGS
from src.retrieval.lexical import BM25
from src.retrieval.query_builder import build_query
from src.retrieval.ranking import combine, load_curated_map, minmax, top_k_indices
from src.retrieval.retriever import Retriever


def test_cosine_matches_numpy(tiny_retriever):
    q = tiny_retriever.embed("worry about results of duty")
    emb = tiny_retriever.embeddings
    expected = (emb @ q) / (np.linalg.norm(emb, axis=1) * np.linalg.norm(q))
    assert np.allclose(tiny_retriever.cosine(q), expected, atol=1e-5)


def test_semantic_search_finds_relevant_verse(tiny_retriever):
    recs = tiny_retriever.search("I worry about the results of my duty", method="semantic", top_k=3)
    assert recs[0].verse.verse_id == "2.47"
    assert [r.rank for r in recs] == [1, 2, 3]
    assert recs[0].semantic_similarity >= recs[1].semantic_similarity


@pytest.mark.parametrize("k,expected", [(0, 1), (3, 3), (50, 6)])
def test_top_k_is_clamped(tiny_retriever, k, expected):
    assert len(tiny_retriever.search("mind duty anger soul", method="semantic", top_k=k)) == min(
        expected, SETTINGS.retrieval.max_top_k)


def test_no_duplicates(tiny_retriever):
    for method in ("semantic", "emotion_query", "emotion_rerank", "hybrid", "lexical"):
        ids = [r.verse.verse_id for r in tiny_retriever.search("anger desire mind", "anger", method, 6)]
        assert len(ids) == len(set(ids)), method


def test_ranking_is_deterministic(tiny_retriever):
    a = [r.verse.verse_id for r in tiny_retriever.search("restless mind", "anxiety", "emotion_rerank", 5)]
    b = [r.verse.verse_id for r in tiny_retriever.search("restless mind", "anxiety", "emotion_rerank", 5)]
    assert a == b


def test_rerank_scores_are_separate_and_bounded(tiny_retriever):
    recs = tiny_retriever.search("restless mind", "anxiety", "emotion_rerank", 5)
    assert recs[0].method == "emotion_rerank"
    for r in recs:
        assert r.semantic_similarity is not None and r.emotion_relevance is not None
        assert 0.0 <= r.final_score <= 1.0 + 1e-6
    assert [r.final_score for r in recs] == sorted([r.final_score for r in recs], reverse=True)


def test_neutral_emotion_falls_back_to_semantic(tiny_retriever):
    assert tiny_retriever.search("soul", "neutral", "emotion_rerank", 2)[0].method == "semantic"


def test_unknown_method_rejected(tiny_retriever):
    with pytest.raises(ValueError):
        tiny_retriever.search("x", method="magic")


def test_translated_only_excludes_gloss_verses(tiny_retriever):
    for method in ("semantic", "emotion_rerank", "hybrid", "lexical"):
        ids = [r.verse.verse_id for r in tiny_retriever.search("alone friend mind", "loneliness", method, 6,
                                                                translated_only=True)]
        assert "6.5" not in ids, method
    assert "6.5" in [r.verse.verse_id for r in tiny_retriever.search("alone friend", None, "semantic", 6)]


def test_missing_metadata_verse_still_retrievable(tiny_verses, fake_model):
    from src.retrieval.embeddings import encode

    tiny_verses[0].sanskrit = ""
    tiny_verses[0].purport = ""
    r = Retriever(tiny_verses, encode(fake_model, [v.retrieval_text for v in tiny_verses]), fake_model)
    assert r.search("fruits of action duty", method="semantic", top_k=1)[0].verse.verse_id == "2.47"


def test_lexical_fallback_without_model(tiny_verses):
    r = Retriever(tiny_verses, None, None)
    assert not r.semantic_available
    recs = r.search("anger desire", "anger", "emotion_rerank", 3)
    assert recs and recs[0].method == "lexical" and recs[0].semantic_similarity is None
    assert recs[0].verse.verse_id == "2.62"


def test_misaligned_embeddings_rejected(tiny_verses, fake_model):
    with pytest.raises(ValueError):
        Retriever(tiny_verses, np.zeros((2, 64), dtype=np.float32), fake_model)


def test_emotion_enriched_query():
    assert build_query("I am worried", "anxiety").startswith("I am worried. Feeling: worry")
    assert build_query("  what is dharma  ", "neutral") == "what is dharma"
    assert build_query("x y", None) == "x y"


def test_ranking_primitives():
    assert np.allclose(minmax(np.array([2.0, 4.0, 6.0])), [0, 0.5, 1])
    assert np.allclose(minmax(np.array([3.0, 3.0])), [1, 1])
    assert np.allclose(combine(np.array([0.0, 1.0]), np.array([1.0, 0.0]), 0.8, 0.2), [0.2, 0.8])
    assert list(top_k_indices(np.array([0.5, 0.9, 0.9, 0.1]), 3)) == [1, 2, 0]  # stable tie-break


def test_bm25_prefers_matching_document():
    bm = BM25(["the mind is restless", "fruits of action", "anger and desire"])
    s = bm.scores("restless mind")
    assert s.argmax() == 0 and s[1] == 0


def test_curated_map_only_reviewed_rows(tmp_path):
    p = tmp_path / "map.csv"
    p.write_text("chapter,verse,emotions,justification,review_status,source,reviewer\n"
                 "2,47,anxiety|stress,x,reviewed,src,me\n6,35,anxiety,y,draft,src,\n", encoding="utf-8")
    assert load_curated_map(p) == {"anxiety": {"2.47"}, "stress": {"2.47"}}
    assert load_curated_map(p, reviewed_only=False)["anxiety"] == {"2.47", "6.35"}
    assert load_curated_map(tmp_path / "missing.csv") == {}


def test_repository_curated_map_has_no_reviewed_rows_yet():
    # Draft rows must never influence ranking until a human marks them reviewed.
    assert load_curated_map(SETTINGS.paths.emotion_verse_map) == {}


def test_curated_bonus_applies_to_reviewed_rows(tiny_verses, fake_model):
    from src.retrieval.embeddings import encode

    emb = encode(fake_model, [v.retrieval_text for v in tiny_verses])
    r = Retriever(tiny_verses, emb, fake_model, curated_map={"anxiety": {"9.26"}})
    recs = r.search("restless mind worry", "anxiety", "emotion_rerank", 6)
    assert any(x.curated and x.verse.verse_id == "9.26" for x in recs)


@pytest.mark.integration
def test_real_index_semantic_search():
    from src.data.loader import load_corpus
    from src.retrieval.embeddings import load_index, load_sentence_model

    verses = load_corpus()
    try:
        model = load_sentence_model()
    except Exception as exc:
        pytest.skip(str(exc))
    r = Retriever(verses, load_index(verses), model)
    ids = [x.verse.verse_id for x in r.search("anger arises from desire and attachment", method="semantic", top_k=5)]
    assert "2.62" in ids or "2.63" in ids
