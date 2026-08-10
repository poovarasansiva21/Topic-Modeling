"""Text cleaning utilities for sentiment and topic modeling."""

from __future__ import annotations

import html
import re
import unicodedata

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
HTML_PATTERN = re.compile(r"<[^>]+>")
MENTION_PATTERN = re.compile(r"@\w+")
WHITESPACE_PATTERN = re.compile(r"\s+")
NOISE_PATTERN = re.compile(r"[\u200b\u200c\u200d\ufeff]")


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def remove_urls(text: str) -> str:
    return URL_PATTERN.sub(" ", text)


def remove_html(text: str) -> str:
    return HTML_PATTERN.sub(" ", html.unescape(text))


def normalize_whitespace(text: str) -> str:
    return WHITESPACE_PATTERN.sub(" ", text).strip()


def remove_noise_characters(text: str) -> str:
    text = NOISE_PATTERN.sub("", text)
    text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    text = MENTION_PATTERN.sub(" ", text)
    text = re.sub(r"[\u2018\u2019\u201c\u201d]", '"', text)
    return text


def clean_text(text: str) -> str:
    """Create a sentiment-friendly cleaned text representation."""

    if text is None:
        return ""

    cleaned = str(text)
    cleaned = normalize_unicode(cleaned)
    cleaned = remove_html(cleaned)
    cleaned = remove_urls(cleaned)
    cleaned = remove_noise_characters(cleaned)
    cleaned = re.sub(r"[^\w\s'’.-]", " ", cleaned)
    cleaned = normalize_whitespace(cleaned)
    return cleaned
