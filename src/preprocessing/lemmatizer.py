"""Lemmatization helpers with a deterministic fallback implementation."""

from __future__ import annotations

from functools import lru_cache


IRREGULAR_LEMMAS = {
    "are": "be",
    "am": "be",
    "is": "be",
    "was": "be",
    "were": "be",
    "been": "be",
    "being": "be",
    "has": "have",
    "have": "have",
    "had": "have",
    "does": "do",
    "did": "do",
    "done": "do",
    "goes": "go",
    "went": "go",
    "gone": "go",
    "students": "student",
    "courses": "course",
    "classes": "class",
    "lessons": "lesson",
    "videos": "video",
    "lectures": "lecture",
    "assignments": "assignment",
    "reviews": "review",
    "ratings": "rating",
}


def _apply_suffix_rules(token: str) -> str:
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ves") and len(token) > 4:
        return token[:-3] + "f"
    if token.endswith(("ches", "shes", "xes", "zes")):
        return token[:-2]
    if token.endswith("ing") and len(token) > 5:
        stem = token[:-3]
        return stem[:-1] if len(stem) > 3 and stem[-1] == stem[-2] else stem
    if token.endswith("ed") and len(token) > 4:
        stem = token[:-2]
        return stem[:-1] if len(stem) > 3 and stem[-1] == stem[-2] else stem
    if token.endswith("s") and not token.endswith(("ss", "us", "is")) and len(token) > 3:
        return token[:-1]
    return token


@lru_cache(maxsize=10000)
def lemmatize_token(token: str) -> str:
    """Return a lemmatized token using a conservative fallback strategy."""

    normalized = token.lower()
    if normalized in IRREGULAR_LEMMAS:
        return IRREGULAR_LEMMAS[normalized]

    try:
        from nltk.stem import WordNetLemmatizer

        lemmatizer = WordNetLemmatizer()
        noun_form = lemmatizer.lemmatize(normalized, pos="n")
        verb_form = lemmatizer.lemmatize(noun_form, pos="v")
        if verb_form:
            return verb_form
    except Exception:
        pass

    return _apply_suffix_rules(normalized)
