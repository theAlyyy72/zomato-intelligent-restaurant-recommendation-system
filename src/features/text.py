"""Text preprocessing for review text."""
from __future__ import annotations

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Negation words change the meaning of a review ("not good"), so they are kept
NEGATIONS = {
    "cannot", "cant", "couldnt", "neither", "never", "no", "nobody",
    "none", "noone", "nor", "not", "nothing", "without",
}
STOP_WORDS = sorted(set(ENGLISH_STOP_WORDS) - NEGATIONS)

# Words of two or more letters, or any single non-ASCII symbol (emoji carry sentiment)
TOKEN_PATTERN = r"(?u)\b[a-z]{2,}\b|[^\x00-\x7f]"

_URL = re.compile(r"https?://\S+|www\.\S+")
_NOT_CONTRACTION = re.compile(r"n't\b")
_INVISIBLE = re.compile("[\ufe0f\u200d]")  # emoji variation selector and joiner
_NON_LETTER = re.compile(r"[^a-z\u0080-\U0010ffff\s]")  # keeps letters and non-ASCII symbols


def clean_text(text: str) -> str:
    """Lowercase the text, expand "n't", drop URLs, digits and punctuation.

    Emoji and other non-ASCII symbols are kept and separated by spaces.
    """
    text = str(text).lower()
    text = _URL.sub(" ", text)
    text = _INVISIBLE.sub("", text)
    text = _NOT_CONTRACTION.sub(" not", text)
    text = _NON_LETTER.sub(" ", text)
    # Put a space around every non-ASCII symbol so each emoji becomes a token
    text = re.sub(r"([^\x00-\x7f])", r" \1 ", text)
    return re.sub(r"\s+", " ", text).strip()
