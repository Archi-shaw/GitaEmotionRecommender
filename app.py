"""GitaEmotionRecommender — Streamlit entry point.

Run:  streamlit run app.py
"""

from __future__ import annotations

import json
import logging
from datetime import datetime

import streamlit as st

from src.config import SETTINGS
from src.emotion.classifier import resolve_emotion
from src.emotion.preprocessing import InvalidInput
from src.emotion.safety import SUPPORT_MESSAGE, needs_support
from src.emotion.taxonomy import APP_EMOTIONS, DISPLAY_NAMES, MANUAL_ONLY
from src.generation.explanation import LLMExplainer, TemplateExplainer
from src.pipeline import RecommenderService
from src.retrieval.retriever import METHODS
from src.ui import components as ui
from src.ui.styles import CSS

logging.basicConfig(level=logging.INFO)

st.set_page_config(page_title="GitaEmotionRecommender", page_icon=":material/self_improvement:", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)

EXAMPLES = [
    "I am feeling anxious about my future. I keep worrying about failing and disappointing my family.",
    "I feel lonely even when people are around me.",
    "I am angry about something that happened at work.",
    "I feel overwhelmed by my responsibilities.",
    "I am confused about an important decision.",
    "I am happy and grateful today.",
]
METHOD_LABELS = {
    "emotion_rerank": "Emotion-aware re-ranking (default)",
    "semantic": "Semantic similarity only",
    "emotion_query": "Emotion-enriched query",
    "hybrid": "Hybrid: keywords + semantic",
}


# ----------------------------------------------------------------- resources
@st.cache_resource(show_spinner=False)
def get_service() -> RecommenderService:
    return RecommenderService.from_disk()


def _state_defaults() -> None:
    ss = st.session_state
    ss.setdefault("analysis", None)
    ss.setdefault("saved", {})
    ss.setdefault("history", [])
    ss.setdefault("keep_history", False)
    ss.setdefault("rec_cache", {})
    ss.setdefault("checkin_text", "")


_state_defaults()

try:
    with st.spinner("Loading the verse library and language models. The first start can take a minute…"):
        SERVICE = get_service()
except Exception as exc:  # corpus missing or corrupt: nothing useful can run
    st.error(f"The application could not start: {exc}")
    st.stop()


N_NO_TRANSLATION = sum(not v.has_translation for v in SERVICE.verses)


# ------------------------------------------------------------------- helpers
def toggle_save(verse_id: str) -> None:
    saved = st.session_state.saved
    if verse_id in saved:
        del saved[verse_id]
    else:
        saved[verse_id] = datetime.now().isoformat(timespec="minutes")


def verse_card(verse, key: str, rec=None, explanation=None, expanded_meanings: bool = False) -> None:
    with st.container(key=f"verse-card-{key}"):
        chips = ui.score_chips(rec) if rec is not None else ""
        st.markdown(ui.verse_body(verse, rank=rec.rank if rec else None, chips=chips), unsafe_allow_html=True)
        if explanation is not None:
            st.markdown(ui.explanation_block(explanation), unsafe_allow_html=True)
        c1, c2 = st.columns([1, 1])
        with c1:
            with st.expander("Word-by-word meanings", expanded=expanded_meanings or not verse.translation):
                st.write(verse.word_meanings or "Not available in the dataset.")
        with c2:
            with st.expander("Commentary (purport) from dataset"):
                if verse.purport:
                    st.write(verse.purport)
                    st.caption("Purport text from the same edition as the translation.")
                else:
                    st.write("No commentary is available in the dataset for this verse.")
        saved = verse.verse_id in st.session_state.saved
        st.button("Saved" if saved else "Save verse", key=f"save-{key}", icon=":material/bookmark:" if saved
                  else ":material/bookmark_border:", on_click=toggle_save, args=(verse.verse_id,))


def fill_example() -> None:
    pick = st.session_state.get("example_pick")
    if pick:
        st.session_state.checkin_text = pick
    st.session_state.example_pick = None


def reset_manual() -> None:
    st.session_state.manual_emotion = "auto"


# ===================================================================== pages
def page_checkin() -> None:
    st.markdown(ui.hero("Gita Emotion Recommender", "Find clarity through the wisdom of the Bhagavad Gita",
                        "Describe what you are feeling in your own words. The app recognises the emotional context, "
                        "finds verses that speak to it, and shows the original text alongside a translation and "
                        "clearly-labelled reflection notes."), unsafe_allow_html=True)
    for w in SERVICE.startup_warnings:
        st.warning(w, icon=":material/warning:")

    st.pills("Try an example", EXAMPLES, key="example_pick", on_change=fill_example,
             label_visibility="visible")
    with st.form("checkin", border=False):
        st.text_area("How are you feeling?", key="checkin_text", height=120, max_chars=2000,
                     placeholder="For example: I keep worrying that I will fail and let my family down…")
        c1, c2, c3 = st.columns([1.1, 1.4, 1])
        with c1:
            top_k = st.slider("Number of verses", 1, SETTINGS.retrieval.max_top_k, SETTINGS.retrieval.default_top_k)
        with c2:
            method = st.selectbox("Ranking method", list(METHOD_LABELS), format_func=METHOD_LABELS.get,
                                  help="See the About page for how each method works and how they compare.")
        with c3:
            use_llm = st.toggle("AI reflection notes", value=LLMExplainer.configured(),
                                disabled=not LLMExplainer.configured(),
                                help="Uses Claude, grounded in the retrieved verse only. Needs ANTHROPIC_API_KEY; "
                                     "otherwise deterministic template notes are used.")
        translated_only = not st.checkbox(
            "Include verses that have no English translation in this dataset", value=False,
            help=f"{N_NO_TRANSLATION} of {len(SERVICE.verses)} verses have only word-by-word meanings. By default they "
                 "are not recommended because they cannot be shown with a translation; restricting to translated "
                 "verses made no measurable difference to retrieval quality.")
        submitted = st.form_submit_button("Find guidance", type="primary", icon=":material/auto_awesome:")

    if submitted:
        text = st.session_state.checkin_text
        try:
            with st.spinner("Understanding how you feel…"):
                result = SERVICE.classify(text)
            st.session_state.analysis = {"text": text, "result": result, "top_k": top_k, "method": method,
                                         "llm": use_llm, "translated_only": translated_only}
            reset_manual()
        except InvalidInput as exc:
            st.session_state.analysis = None
            st.warning(str(exc), icon=":material/edit_note:")
        except Exception as exc:
            st.session_state.analysis = None
            st.error(f"Something went wrong while analysing your text: {exc}")

    analysis = st.session_state.analysis
    if not analysis:
        st.markdown('<div class="notice" style="margin-top:1rem">Your words are processed in this session only. '
                    'Nothing is stored unless you turn on session history.</div>', unsafe_allow_html=True)
        st.markdown(ui.disclaimer(), unsafe_allow_html=True)
        return
    result = analysis["result"]
    text = analysis["text"]

    if needs_support(text):
        st.markdown(ui.support_block(SUPPORT_MESSAGE), unsafe_allow_html=True)
        st.write("")

    left, right = st.columns([1.35, 1], gap="large")
    with right:
        options = ["auto"] + list(APP_EMOTIONS)
        st.selectbox("Does this feel right? Adjust the emotion", options, key="manual_emotion",
                     format_func=lambda e: f"Use detected ({DISPLAY_NAMES[result.label]})" if e == "auto"
                     else DISPLAY_NAMES[e] + (" · manual only" if e in MANUAL_ONLY else ""))
        notes = []
        if result.is_fallback:
            notes.append(f"The emotion model is unavailable, so a simple keyword matcher was used. "
                         f"Reason: {result.error}")
        if result.low_confidence:
            notes.append("The model is not confident about this text. Consider choosing the emotion yourself.")
        if result.ambiguous and result.secondary:
            notes.append(f"Your words carry more than one feeling: {DISPLAY_NAMES[result.label]} and "
                         f"{DISPLAY_NAMES[result.secondary]} score similarly.")
        if result.short_input:
            notes.append("Short inputs are hard to read. A sentence or two gives better results.")
        if result.truncated:
            notes.append("Your text was long, so only the first part was analysed.")
        for n in notes:
            st.info(n, icon=":material/info:")
        if result.raw_labels:
            with st.expander("Model's original GoEmotions labels"):
                st.caption("Top raw labels from the classifier before mapping to the app's categories.")
                for lab, score in result.raw_labels:
                    st.write(f"{lab}: {score:.2f}")
    manual = st.session_state.get("manual_emotion", "auto")
    emotion, origin = resolve_emotion(result, None if manual == "auto" else manual)
    with left:
        st.markdown(ui.emotion_panel(result, emotion, origin), unsafe_allow_html=True)

    explainer = (LLMExplainer() if analysis["llm"] and LLMExplainer.configured() else TemplateExplainer())
    cache_key = (text, emotion, analysis["method"], analysis["top_k"], explainer.provider,
                 analysis["translated_only"])
    cache = st.session_state.rec_cache
    if cache_key not in cache:
        try:
            with st.spinner("Finding verses that speak to this…"):
                cache[cache_key] = SERVICE.recommend(text, emotion_result=result,
                                                     manual_emotion=None if manual == "auto" else manual,
                                                     top_k=analysis["top_k"], method=analysis["method"],
                                                     explainer=explainer,
                                                     translated_only=analysis["translated_only"])
        except Exception as exc:
            st.error(f"Could not retrieve recommendations: {exc}")
            return
        if st.session_state.keep_history:
            recset = cache[cache_key]
            st.session_state.history.insert(0, {
                "time": datetime.now().strftime("%H:%M"), "text": text, "emotion": DISPLAY_NAMES[emotion],
                "origin": origin, "method": recset.method,
                "verses": ", ".join(r.verse.verse_id for r, _ in recset.items)})
    recset = cache[cache_key]

    st.markdown(f"### Verses for {DISPLAY_NAMES[emotion].lower()}")
    st.caption(f"{METHODS.get(recset.method, recset.method)} Verse cards keep the dataset's Sanskrit, "
               "transliteration and translation separate from the application-generated reflection notes.")
    for w in recset.warnings:
        st.warning(w)
    if recset.low_relevance:
        st.info("These verses are only loosely related to what you wrote (best similarity "
                f"{recset.top_similarity:.2f}). Try describing your situation or feeling in a sentence or two.",
                icon=":material/travel_explore:")
    if not recset.items:
        st.info("No verses matched. Try describing your situation in a little more detail.")
    for rec, exp in recset.items:
        verse_card(rec.verse, key=f"rec-{rec.verse.verse_id}", rec=rec, explanation=exp)
        st.write("")
    st.markdown(ui.disclaimer(), unsafe_allow_html=True)


def page_explore() -> None:
    st.markdown("## Explore the Bhagavad Gita")
    st.caption(f"{len(SERVICE.verses)} verses across 18 chapters. "
               f"{sum(v.has_translation for v in SERVICE.verses)} have an English translation in this dataset.")
    browse, search = st.tabs(["Browse by chapter", "Search"])
    with browse:
        chapters = sorted({v.chapter for v in SERVICE.verses})
        counts = {c: sum(1 for v in SERVICE.verses if v.chapter == c) for c in chapters}
        c1, c2 = st.columns(2)
        with c1:
            chapter = st.selectbox("Chapter", chapters, format_func=lambda c: f"Chapter {c} · {counts[c]} verses")
        in_chapter = [v for v in SERVICE.verses if v.chapter == chapter]
        with c2:
            verse = st.selectbox("Verse", in_chapter, format_func=lambda v: f"Verse {v.verse}"
                                 + ("" if v.has_translation else " (no translation)"))
        verse_card(verse, key=f"browse-{verse.verse_id}")
    with search:
        c1, c2 = st.columns([2, 1])
        with c1:
            query = st.text_input("Search verses", placeholder="e.g. duty, mind, fear, karma-phala")
        with c2:
            mode = st.radio("Match", ["Exact words", "Meaning"], horizontal=True,
                            help="Exact words searches translation, transliteration and word meanings. "
                                 "Meaning uses semantic similarity.")
        f1, f2 = st.columns(2)
        with f1:
            only_tr = st.checkbox("Only verses with an English translation")
        with f2:
            chapter_filter = st.multiselect("Chapters", sorted({v.chapter for v in SERVICE.verses}))
        if not query.strip():
            st.info("Enter a word or phrase to search.")
            return
        if mode == "Meaning" and SERVICE.retriever.semantic_available:
            hits = [r.verse for r in SERVICE.retriever.search(query, method="semantic", top_k=SETTINGS.retrieval.max_top_k)]
        else:
            hits = SERVICE.retriever.keyword_search(query, limit=200)
        hits = [v for v in hits if (not only_tr or v.has_translation) and (not chapter_filter or v.chapter in chapter_filter)]
        st.caption(f"{len(hits)} result(s){' (showing first 20)' if len(hits) > 20 else ''}")
        if not hits:
            st.info("No verses matched these filters.")
        for v in hits[:20]:
            verse_card(v, key=f"search-{v.verse_id}")
            st.write("")


def page_saved() -> None:
    st.markdown("## Saved verses")
    st.caption("Saved for this browser session only. They are cleared when the session ends; download them to keep.")
    saved = st.session_state.saved
    if not saved:
        st.info("You haven't saved any verses yet. Use “Save verse” on any verse card.")
        return
    by_id = {v.verse_id: v for v in SERVICE.verses}
    export = [{"verse_id": vid, "saved_at": ts, "translation": by_id[vid].translation,
               "transliteration": by_id[vid].transliteration} for vid, ts in saved.items() if vid in by_id]
    st.download_button("Download saved verses (JSON)", json.dumps(export, ensure_ascii=False, indent=2),
                       file_name="saved_gita_verses.json", mime="application/json", icon=":material/download:")
    for vid in list(saved):
        if vid in by_id:
            verse_card(by_id[vid], key=f"saved-{vid}")
            st.write("")


def page_history() -> None:
    st.markdown("## Session history")
    st.toggle("Keep a history of my check-ins for this session", key="keep_history",
              help="Off by default. When on, your text, the emotion and the recommended verse ids are kept in this "
                   "browser session only and never written to disk.")
    if not st.session_state.keep_history:
        st.info("History is off. Your check-ins are not recorded.")
    hist = st.session_state.history
    if hist:
        st.dataframe(hist, hide_index=True, use_container_width=True)
        if st.button("Clear history", icon=":material/delete:"):
            st.session_state.history = []
            st.rerun()
    elif st.session_state.keep_history:
        st.caption("No check-ins recorded yet.")


def page_about() -> None:
    st.markdown("## About this project")
    st.markdown(ABOUT_MD)
    st.markdown(ui.disclaimer(), unsafe_allow_html=True)


ABOUT_MD = f"""
**GitaEmotionRecommender** recommends Bhagavad Gita verses for a described emotional situation.

#### Pipeline
1. **Input validation**: empty and non-text input is rejected, and very long input is truncated.
2. **Emotion classification**: `{SETTINGS.models.emotion_model}` (RoBERTa-base fine-tuned on GoEmotions, 28 labels).
   Labels are mapped to app categories (for example *nervousness* to Anxiety). *Stress* and *Loneliness* have no
   GoEmotions label and can only be chosen manually. If the model cannot load, a **keyword fallback** is used and
   labelled as such.
3. **Retrieval**: `{SETTINGS.models.embedding_model}` sentence embeddings over the English text of each verse
   (verified translation, or word-meaning glosses where no translation exists), compared by cosine similarity.
4. **Ranking**: the default re-ranks the top {SETTINGS.retrieval.candidate_pool} semantic candidates with
   `{SETTINGS.retrieval.alpha} × semantic + {SETTINGS.retrieval.beta} × emotion fit` (both min–max normalised).
   Emotion fit is the similarity between the verse and a short description of the emotion.
5. **Explanation**: template-based notes grounded in the verse's own translation, or optional Claude-generated
   notes that see only the retrieved verse. They are always shown apart from the source text.

#### What the evaluation found
On a 24-query, author-curated relevance set, the move from the original app's Sanskrit-script embeddings to
English verse text raised nDCG@10 from 0.02 to about 0.20. The emotion-aware variants performed on par with plain
semantic search, with no measurable gain. Full results are in `results/` and `docs/evaluation.md`.

#### Limitations
- Classifier scores are not calibrated probabilities, and the model was trained on Reddit comments.
- {N_NO_TRANSLATION} of {len(SERVICE.verses)} verses have no English translation in the dataset.
- The relevance set is small and was not reviewed by a domain expert.
- Reflection notes are interpretations, not scripture.
"""


pages = [
    st.Page(page_checkin, title="Check-in", icon=":material/self_improvement:", default=True),
    st.Page(page_explore, title="Explore", icon=":material/menu_book:", url_path="explore"),
    st.Page(page_saved, title="Saved", icon=":material/bookmarks:", url_path="saved"),
    st.Page(page_history, title="History", icon=":material/history:", url_path="history"),
    st.Page(page_about, title="About", icon=":material/info:", url_path="about"),
]
st.navigation(pages, position="top").run()
