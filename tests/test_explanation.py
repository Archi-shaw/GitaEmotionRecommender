import json
import re
from types import SimpleNamespace

from src.generation.explanation import LLMExplainer, TemplateExplainer, detect_themes, get_explainer
from tests.conftest import make_verse

REF = re.compile(r"\b\d{1,2}\.\d{1,2}\b")


def _all_text(exp):
    return " ".join([exp.teaching, exp.relevance, exp.reflection])


def test_template_quotes_translation_verbatim(tiny_verses):
    v = tiny_verses[0]
    exp = TemplateExplainer().explain(v, "I worry about my exam results", "anxiety")
    assert exp.provider == "template"
    assert exp.grounded_quote and exp.grounded_quote in v.translation
    assert exp.grounded_quote in exp.teaching


def test_template_never_mentions_other_verses(tiny_verses):
    for v in tiny_verses:
        exp = TemplateExplainer().explain(v, "I am angry and worried about 3.14 things", "anger")
        assert set(REF.findall(_all_text(exp))) <= {v.verse_id}


def test_template_shared_theme_drives_reflection(tiny_verses):
    exp = TemplateExplainer().explain(tiny_verses[1], "I get angry when my desire is blocked", "anger")
    assert "anger and desire" in exp.themes
    assert "anger" in exp.reflection.lower()


def test_template_does_not_force_unrelated_theme(tiny_verses):
    v = make_verse("16.4", "Pride, arrogance and harshness belong to the demoniac.")
    exp = TemplateExplainer().explain(v, "I feel calm today", "joy")
    assert "anger" not in exp.reflection.lower()


def test_template_handles_missing_translation(tiny_verses):
    gloss_verse = tiny_verses[4]
    exp = TemplateExplainer().explain(gloss_verse, "I feel alone", "loneliness")
    assert exp.grounded_quote == ""
    assert "no English translation" in exp.teaching


def test_detect_themes():
    assert detect_themes("You have a right to your duty but not to the fruits of action")[0] == \
        "action without attachment to results"
    assert detect_themes("") == []


class FakeClient:
    def __init__(self, payload=None, error=None, stop="end_turn"):
        self.payload, self.error, self.stop, self.calls = payload, error, stop, []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        if self.error:
            raise self.error
        return SimpleNamespace(stop_reason=self.stop,
                               content=[SimpleNamespace(type="text", text=json.dumps(self.payload))])


def test_llm_explainer_uses_only_retrieved_verse(tiny_verses):
    client = FakeClient({"teaching": "Act without clinging.", "relevance": "You worry about results.",
                         "reflection": "What is in your control?"})
    exp = LLMExplainer(model="claude-opus-5-5", client=client).explain(tiny_verses[0], "exam worry", "anxiety")
    assert exp.provider == "llm:claude-opus-5-5"
    assert exp.teaching == "Act without clinging." and exp.grounded_quote in tiny_verses[0].translation
    prompt = client.calls[0]["messages"][0]["content"]
    assert tiny_verses[0].translation in prompt and 'verse id="2.47"' in prompt
    assert tiny_verses[1].translation not in prompt
    assert client.calls[0]["output_config"]["format"]["type"] == "json_schema"


def test_llm_failure_falls_back_to_template(tiny_verses):
    exp = LLMExplainer(client=FakeClient(error=ConnectionError("offline"))).explain(tiny_verses[0], "worry", "anxiety")
    assert exp.provider == "template" and "LLM unavailable" in exp.note


def test_llm_bad_stop_reason_falls_back(tiny_verses):
    exp = LLMExplainer(client=FakeClient(payload={}, stop="refusal")).explain(tiny_verses[0], "worry", "anxiety")
    assert exp.provider == "template"


def test_llm_not_used_without_translation(tiny_verses):
    client = FakeClient({"teaching": "x", "relevance": "y", "reflection": "z"})
    exp = LLMExplainer(client=client).explain(tiny_verses[4], "alone", "loneliness")
    assert exp.provider == "template" and not client.calls


def test_get_explainer_without_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert isinstance(get_explainer(), TemplateExplainer)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    assert isinstance(get_explainer(), LLMExplainer)
