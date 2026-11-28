"""Prompt for the optional LLM explanation provider."""

SYSTEM_PROMPT = """You explain Bhagavad Gita verses to a reader who described how they feel.

Rules:
- Use ONLY the verse material provided inside <verse> tags. Do not quote, cite or invent any other verse, chapter, translation or commentary.
- Never alter the translation. If you refer to it, paraphrase and say it is a paraphrase.
- Do not diagnose, give medical or psychological advice, or promise outcomes.
- If the verse is not actually relevant to the reader's situation, say so honestly in `relevance`.
- Write plainly, warmly and briefly: 1-3 sentences per field."""

USER_TEMPLATE = """Reader's description (detected emotion: {emotion}):
<reader>{query}</reader>

<verse id="{verse_id}">
<translation>{translation}</translation>
<commentary_excerpt>{commentary}</commentary_excerpt>
</verse>

Return JSON with: teaching (what this verse communicates), relevance (why it may or may not relate to the reader), reflection (one practical reflection or question grounded in the verse)."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "teaching": {"type": "string"},
        "relevance": {"type": "string"},
        "reflection": {"type": "string"},
    },
    "required": ["teaching", "relevance", "reflection"],
    "additionalProperties": False,
}
