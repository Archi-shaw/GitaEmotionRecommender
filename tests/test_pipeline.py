"""End-to-end pipeline behaviour with fake models (no downloads), plus real-corpus metadata checks."""

from collections import Counter

import pytest

from src.data.loader import load_corpus
from src.emotion.classifier import EmotionClassifier
from src.emotion.preprocessing import InvalidInput
from src.pipeline import RecommenderService
from src.retrieval.embeddings import EmbeddingError
from tests.test_emotion import StubClassifier, _raw


@pytest.fixture
def service(tiny_verses, tiny_retriever):
    return RecommenderService(tiny_verses, tiny_retriever, StubClassifier(_raw(anger=0.9)))


def test_recommend_uses_prediction_and_returns_grounded_items(service):
    rs = service.recommend("my desire turns into anger", top_k=3, translated_only=False)
    assert rs.emotion == "anger" and rs.emotion_origin == "model_predicted"
    assert 1 <= len(rs.items) <= 3
    for rec, exp in rs.items:
        assert exp.grounded_quote == "" or exp.grounded_quote in rec.verse.translation
    ids = [rec.verse.verse_id for rec, _ in rs.items]
    assert len(ids) == len(set(ids))


def test_manual_emotion_overrides_prediction(service):
    rs = service.recommend("my desire turns into anger", manual_emotion="loneliness")
    assert (rs.emotion, rs.emotion_origin) == ("loneliness", "user_selected")


def test_translated_only_default_excludes_gloss_verse(service):
    rs = service.recommend("alone friend elevate mind", manual_emotion="loneliness", top_k=6)
    assert all(rec.verse.has_translation for rec, _ in rs.items)


def test_low_relevance_flag_for_off_topic_input(service):
    rs = service.recommend("pizza recipe with extra cheese", top_k=3)
    assert rs.top_similarity is not None and rs.low_relevance
    on_topic = service.recommend("restless mind difficult to control by practice", manual_emotion="anxiety")
    assert not on_topic.low_relevance


def test_invalid_input_is_rejected(service):
    with pytest.raises(InvalidInput):
        service.recommend("   ")


def test_crisis_text_sets_support_flag(service):
    assert service.recommend("I want to end my life", manual_emotion="sadness").support_message


def test_from_disk_degrades_to_keyword_retrieval(monkeypatch):
    def broken(*a, **k):
        raise EmbeddingError("simulated download failure")

    monkeypatch.setattr("src.pipeline.load_sentence_model", broken)
    monkeypatch.setattr("src.pipeline.EmotionClassifier", lambda: EmotionClassifier(disable_transformer=True))
    svc = RecommenderService.from_disk(prefer_llm=False)
    assert any("keyword (BM25)" in w for w in svc.startup_warnings)
    assert any("keyword fallback" in w for w in svc.startup_warnings)
    rs = svc.recommend("anger arises from desire and attachment")
    assert rs.items and rs.method == "lexical" and rs.top_similarity is None
    assert rs.emotion_origin == "keyword_fallback"


# ------------------------------------------------------------ verse metadata
EXPECTED_VERSES_PER_CHAPTER = [47, 72, 43, 42, 29, 47, 30, 28, 34, 42, 55, 20, 35, 27, 20, 24, 28, 78]


def test_real_corpus_numbering_is_complete_and_contiguous():
    verses = load_corpus()
    counts = Counter(v.chapter for v in verses)
    assert [counts[c] for c in range(1, 19)] == EXPECTED_VERSES_PER_CHAPTER
    for ch in range(1, 19):
        nums = sorted(v.verse for v in verses if v.chapter == ch)
        assert nums == list(range(1, len(nums) + 1)), ch
    assert all(v.verse_id == f"{v.chapter}.{v.verse}" for v in verses)


def test_real_corpus_translations_are_verified_and_same_chapter():
    for v in load_corpus():
        assert v.sanskrit and any("ऀ" <= c <= "ॿ" for c in v.sanskrit), v.verse_id
        if v.has_translation:
            assert v.alignment_score >= 0.70
            assert v.translation_ref.split(".")[0] == str(v.chapter), v.verse_id
        else:
            assert v.retrieval_text_source == "word_meanings" and v.purport == ""
