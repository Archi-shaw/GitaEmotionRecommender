"""Detection of possible crisis language.

This is a conservative phrase list, not a risk-assessment model. When it fires, the
app leads with a support message and helpline information before any verse.
"""

from __future__ import annotations

import re

_PATTERNS = [
    r"\bkill(ing)? myself\b",
    r"\bsuicid(e|al)\b",
    r"\bend (it all|my life)\b",
    r"\btake my (own )?life\b",
    r"\b(don'?t|do not) want to (live|be alive|exist)\b",
    r"\bwant to die\b",
    r"\bbetter off dead\b",
    r"\b(hurt|harm|cut)(ting)? myself\b",
    r"\bself[- ]harm\b",
    r"\bno reason to live\b",
]
_RE = re.compile("|".join(_PATTERNS), re.IGNORECASE)

SUPPORT_MESSAGE = (
    "It sounds like you may be going through something very painful. You deserve support from a person "
    "right now, not only from a book. If you might act on thoughts of harming yourself, please contact "
    "local emergency services or a crisis line now: in India, Tele-MANAS (14416 or 1-800-891-4416); in the "
    "US, call or text 988; elsewhere, find a local line at findahelpline.com. Reaching out to someone you "
    "trust can also help."
)


def needs_support(text: str) -> bool:
    return bool(_RE.search(text or ""))
