import pytest

from src.emotion.classifier import EmotionClassifier, resolve_emotion
from src.emotion.fallback import keyword_scores
from src.emotion.preprocessing import MAX_CHARS, InvalidInput, validate_input
from src.emotion.safety import needs_support
from src.emotion.taxonomy import APP_EMOTIONS, GOEMOTIONS_TO_APP, MANUAL_ONLY, MODEL_SUPPORTED, map_goemotions

GOEMOTIONS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity", "desire",
    "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief", "joy",
    "love", "nervousness", "optimism", "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral",
]


class StubClassifier(EmotionClassifier):
    """Transformer path with a scripted raw-score function (no model download)."""

    def __init__(self, scores: dict):
        super().__init__(disable_transformer=False)
        self._scores = scores

    def load(self):
        return True

    def raw_scores(self, texts):
        return [dict(self._scores) for _ in texts]


def _raw(**kw):
    base = {lab: 0.01 for lab in GOEMOTIONS}
    base.update(kw)
    return base


# ------------------------------------------------------------- validation
@pytest.mark.parametrize("bad", ["", "   ", None, "!!!", "12345"])
def test_invalid_inputs_rejected(bad):
    with pytest.raises(InvalidInput):
        validate_input(bad)


def test_long_input_truncated():
    c = validate_input("worry " * 1000)
    assert c.truncated and len(c.text) <= MAX_CHARS


def test_short_input_flagged():
    assert validate_input("sad").is_short


# --------------------------------------------------------------- taxonomy
def test_every_goemotions_label_is_mapped_or_explicitly_unmapped():
    assert set(GOEMOTIONS) - set(GOEMOTIONS_TO_APP) == {"desire"}


def test_manual_only_categories_are_never_model_categories():
    assert set(MANUAL_ONLY) == {"stress", "loneliness"}
    assert not set(MANUAL_ONLY) & set(MODEL_SUPPORTED)


def test_mapping_uses_max_not_sum():
    out = map_goemotions({"sadness": 0.4, "grief": 0.3, "disappointment": 0.3})
    assert out["sadness"] == pytest.approx(0.4)


# ------------------------------------------------------- transformer path
def test_transformer_prediction_and_mapping():
    r = StubClassifier(_raw(nervousness=0.8, fear=0.2)).predict("I am worried about tomorrow")
    assert r.source == "transformer" and r.label == "anxiety"
    assert r.confidence == pytest.approx(0.8)
    assert not r.low_confidence and not r.is_fallback
    assert r.raw_labels[0] == ("nervousness", pytest.approx(0.8))
    assert "stress" not in r.scores and "loneliness" not in r.scores


def test_low_confidence_flag():
    r = StubClassifier(_raw(neutral=0.2)).predict("hmm, today was a day")
    assert r.low_confidence


def test_ambiguous_flag_for_mixed_emotions():
    r = StubClassifier(_raw(joy=0.55, sadness=0.5)).predict("happy for her but sad she is leaving")
    assert r.ambiguous and r.secondary == "sadness"


def test_manual_override_takes_precedence():
    r = StubClassifier(_raw(joy=0.9)).predict("great day")
    assert resolve_emotion(r, "loneliness") == ("loneliness", "user_selected")
    assert resolve_emotion(r, None) == ("joy", "model_predicted")
    assert resolve_emotion(r, "not-an-emotion") == ("joy", "model_predicted")
    assert resolve_emotion(None, None) == ("neutral", "default")


def test_inference_failure_falls_back_visibly():
    class Broken(StubClassifier):
        def raw_scores(self, texts):
            raise RuntimeError("boom")

    r = Broken({}).predict("I am so angry at him")
    assert r.is_fallback and r.label == "anger" and "boom" in r.error


def test_model_loading_failure_uses_fallback():
    clf = EmotionClassifier(model_id="this-org-does-not-exist/no-model", revision="main", disable_transformer=False)
    r = clf.predict("I feel lonely and nobody talks to me")
    assert not clf.available and clf.load_error
    assert r.is_fallback and r.label == "loneliness"
    assert resolve_emotion(r, None)[1] == "keyword_fallback"


def test_disabled_transformer_uses_fallback():
    r = EmotionClassifier(disable_transformer=True).predict("I am grateful and thankful")
    assert r.is_fallback and r.label == "gratitude"


# --------------------------------------------------------------- fallback
def test_fallback_negation():
    assert max(keyword_scores("I am not angry anymore").items(), key=lambda kv: kv[1])[0] == "neutral"


def test_fallback_no_cues_is_neutral():
    s = keyword_scores("I went to the market")
    assert s["neutral"] == 1.0 and set(s) == set(APP_EMOTIONS)


# ----------------------------------------------------------------- safety
@pytest.mark.parametrize("text", ["I want to kill myself", "sometimes I don't want to live", "thinking about suicide"])
def test_crisis_language_detected(text):
    assert needs_support(text)


@pytest.mark.parametrize("text", ["this deadline is killing me", "I am anxious about my exam"])
def test_ordinary_language_not_flagged(text):
    assert not needs_support(text)


# ------------------------------------------------------------ integration
@pytest.mark.integration
def test_real_model_predictions():
    clf = EmotionClassifier(disable_transformer=False)
    if not clf.load():
        pytest.skip(f"model not available offline: {clf.load_error}")
    cases = {"I am so nervous about my exam tomorrow": "anxiety", "I am furious with him": "anger",
             "Thank you so much for everything": "gratitude", "I am confused about what to do": "confusion"}
    for text, expected in cases.items():
        r = clf.predict(text)
        assert r.source == "transformer" and r.label == expected, (text, r.top(3))
