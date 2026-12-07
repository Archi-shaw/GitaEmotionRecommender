"""Streamlit AppTest checks.

These start the real app script. The emotion transformer is disabled via
GITA_DISABLE_TRANSFORMER=1 (keyword fallback), so the tests exercise the UI
workflow, not live model quality. The embedding model must be in the local cache.
"""

import os

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = os.path.join(os.path.dirname(os.path.dirname(__file__)), "app.py")


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("GITA_DISABLE_TRANSFORMER", "1")  # read by EmotionClassifier at construction
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    return at


def test_app_starts_without_exceptions(app):
    assert not app.exception
    assert any("Find clarity" in m.value for m in app.markdown)


def test_empty_input_shows_validation(app):
    app.text_area(key="checkin_text").set_value("   ")
    app.get("form_submit_button")[0].click()
    app.run()
    assert not app.exception
    assert any("describe how you are feeling" in w.value.lower() for w in app.warning)


def test_checkin_produces_recommendations(app):
    app.text_area(key="checkin_text").set_value("I am so angry at my colleague and I feel frustrated")
    app.get("form_submit_button")[0].click()
    app.run()
    assert not app.exception
    html = " ".join(m.value for m in app.markdown)
    assert "Emotional context" in html and "Anger" in html
    assert "Keyword fallback" in html  # fallback is clearly labelled
    assert "Chapter" in html and "Reflection notes" in html


def test_manual_override_changes_emotion(app):
    app.text_area(key="checkin_text").set_value("I am so angry at my colleague")
    app.get("form_submit_button")[0].click()
    app.run()
    app.selectbox(key="manual_emotion").set_value("loneliness")
    app.run()
    assert not app.exception
    html = " ".join(m.value for m in app.markdown)
    assert "Selected by you" in html and "Verses for loneliness" in html


def test_crisis_text_shows_support_message(app):
    app.text_area(key="checkin_text").set_value("I don't want to live anymore")
    app.get("form_submit_button")[0].click()
    app.run()
    assert not app.exception
    assert any("support" in m.value and "14416" in m.value for m in app.markdown)


def test_off_topic_input_shows_low_relevance_notice(app):
    app.text_area(key="checkin_text").set_value("best pizza recipe with cheese")
    app.get("form_submit_button")[0].click()
    app.run()
    assert not app.exception
    assert any("loosely related" in i.value for i in app.info)
