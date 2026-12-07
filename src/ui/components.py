"""Reusable HTML fragments. All dataset and user text is HTML-escaped here."""

from __future__ import annotations

from html import escape

from src.data.loader import TRANSLATION_SOURCE, Verse
from src.emotion.classifier import EmotionResult
from src.emotion.taxonomy import DISPLAY_NAMES, MANUAL_ONLY
from src.generation.explanation import Explanation
from src.retrieval.retriever import Recommendation

DISCLAIMER = ("This application provides educational and spiritual reflections inspired by the Bhagavad Gita. "
              "It is not a medical or mental-health diagnostic service and does not replace professional care.")

ORIGIN_LABELS = {
    "model_predicted": ("model", "Detected by model"),
    "user_selected": ("user", "Selected by you"),
    "keyword_fallback": ("fallback", "Keyword fallback (not ML)"),
    "default": ("fallback", "Default"),
}


def hero(eyebrow: str, title: str, body: str) -> str:
    return (f'<div class="hero"><div class="eyebrow">{escape(eyebrow)}</div><h1>{escape(title)}</h1>'
            f'<p>{escape(body)}</p><div class="rule"></div></div>')


def emotion_panel(result: EmotionResult, resolved: str, origin: str) -> str:
    cls, origin_text = ORIGIN_LABELS.get(origin, ("model", origin))
    if result.is_fallback:
        source = '<span class="badge fallback">Keyword fallback · rule-based, not a model</span>'
    else:
        source = f'<span class="badge model">{escape(result.model_id or "transformer")}</span>'
    rows = []
    for i, (emo, score) in enumerate(result.top(5)):
        width = max(2, round(score * 100))
        rows.append(f'<div class="bar-row{" top" if i == 0 else ""}"><span>{escape(DISPLAY_NAMES[emo])}</span>'
                    f'<div class="bar"><span style="width:{width}%"></span></div><span>{score:.2f}</span></div>')
    shown = DISPLAY_NAMES.get(resolved, resolved)
    predicted_line = ""
    if origin == "user_selected":
        predicted_line = (f'<div class="emo-sub">Model suggested <b>{escape(DISPLAY_NAMES[result.label])}</b> '
                          f'({result.confidence:.2f}); your selection is used for recommendations.</div>')
    return (f'<div class="panel"><div class="label" style="margin-top:0">Emotional context</div>'
            f'<div class="emo-title">{escape(shown)}</div>'
            f'<div class="emo-sub"><span class="badge {cls}">{escape(origin_text)}</span> &nbsp;{source}</div>'
            f'{predicted_line}'
            f'<div class="label">Model scores by category</div>{"".join(rows)}'
            f'<div class="source">Scores are raw classifier outputs (sigmoid per label, max-pooled per category). '
            f'They are not calibrated probabilities. '
            f'{"/".join(DISPLAY_NAMES[m] for m in MANUAL_ONLY)} have no model label and can only be selected manually.'
            f'</div></div>')


def score_chips(rec: Recommendation) -> str:
    chips = [f'<span class="chip gold" title="Ranking score used to order results (not a probability)">'
             f'Ranking {rec.final_score:.2f}</span>']
    if rec.semantic_similarity is not None:
        chips.append(f'<span class="chip" title="Cosine similarity between your words and the verse">'
                     f'Semantic {rec.semantic_similarity:.2f}</span>')
    if rec.emotion_relevance is not None:
        chips.append(f'<span class="chip" title="Cosine similarity between the verse and the emotion description">'
                     f'Emotion fit {rec.emotion_relevance:.2f}</span>')
    if rec.lexical_score is not None:
        chips.append(f'<span class="chip" title="BM25 keyword score">Keyword {rec.lexical_score:.1f}</span>')
    if rec.curated:
        chips.append('<span class="chip" title="Listed in the reviewed emotion-verse map">Curated</span>')
    return f'<div class="chips">{"".join(chips)}</div>'


def verse_body(verse: Verse, rank: int | None = None, chips: str = "") -> str:
    rank_html = f'<span class="rank">#{rank}</span>' if rank else ""
    parts = [f'<div class="verse-head"><div class="verse-ref">{rank_html}Chapter {verse.chapter} · Verse {verse.verse}'
             f'</div>{chips}</div>']
    if verse.sanskrit:
        parts.append(f'<div class="sanskrit" lang="sa">{escape(verse.sanskrit)}</div>')
    if verse.transliteration:
        parts.append(f'<div class="translit">{escape(verse.transliteration)}</div>')
    if verse.translation:
        parts.append('<div class="label">Translation</div>'
                     f'<div class="translation">{escape(verse.translation)}</div>'
                     f'<div class="source">Source: {escape(TRANSLATION_SOURCE)}'
                     f'{" · aligned from verse " + escape(verse.translation_ref) if verse.translation_ref != verse.verse_id else ""}'
                     '</div>')
    else:
        parts.append('<div class="notice">No English translation is available in this dataset for this verse. '
                     'Its word-by-word meanings are shown below.</div>')
    return "".join(parts)


def explanation_block(exp: Explanation) -> str:
    provider = ("Template-based notes built from the verse text (no language model)"
                if exp.provider == "template" else f"Generated by {exp.provider.split(':', 1)[1]} from this verse only")
    note = f' · {escape(exp.note)}' if exp.note else ""
    return (f'<div class="gen"><div class="label">Reflection notes · application-generated, not scripture</div>'
            f'<p><b>Teaching.</b> {escape(exp.teaching)}</p>'
            f'<p><b>Why it may relate to you.</b> {escape(exp.relevance)}</p>'
            f'<p><b>Reflection.</b> {escape(exp.reflection)}</p>'
            f'<div class="provider">{escape(provider)}{note}</div></div>')


def support_block(message: str) -> str:
    return f'<div class="support"><b>You don\'t have to face this alone.</b><br>{escape(message)}</div>'


def disclaimer() -> str:
    return f'<div class="disclaimer">{escape(DISCLAIMER)}</div>'
