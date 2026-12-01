"""Input validation, clause segmentation, and structured travel slot helpers for MyTravelHelper."""

from __future__ import annotations

import re
from typing import Any


class ValidationError(ValueError):
    """Raised when user-supplied text or configuration fails validation."""


_WHITESPACE_RE = re.compile(r"[ \t]+")
_ABBREV_PLACEHOLDER = "<DOT>"
_ABBREVIATIONS = (
    "Mr.",
    "Mrs.",
    "Ms.",
    "Dr.",
    "St.",
    "Ave.",
    "Rd.",
    "Mt.",
    "No.",
    "e.g.",
    "i.e.",
    "vs.",
    "U.S.",
    "U.K.",
)

# Contrastive / conjunctive splitters critical for Aspect-Based Sentiment Analysis
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[.!?;]+|\n+|,\s*(?=(?:but|however|although|though|yet|whereas|while|except|"
    r"nhưng|tuy nhiên|mặc dù|dù)\b)|\b(?:but|however|although|whereas|tuy nhiên|nhưng)\b)",
    flags=re.IGNORECASE,
)

# Structured travel patterns complementing Transformer NER
_MONEY_RE = re.compile(
    r"(?:(?:\$|€|£|¥)\s?\d[\d,]*(?:\.\d{1,2})?|"
    r"\b\d[\d,]*(?:\.\d{1,2})?\s?(?:USD|EUR|GBP|JPY|VND|AUD|SGD|THB|dollars?|euros?|bucks|triệu|nghìn|ngàn|đồng)\b|"
    r"\b(?:USD|EUR|GBP|VND|SGD)\s?\d[\d,]*(?:\.\d{1,2})?\b)",
    flags=re.IGNORECASE,
)

_DATE_DURATION_RE = re.compile(
    r"(?:\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{1,2}(?:st|nd|rd|th)?(?:\s*(?:[-–]|to)\s*(?:(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|"
    r"Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
    r"Nov(?:ember)?|Dec(?:ember)?)\s+)?\d{1,2}(?:st|nd|rd|th)?)?(?:,?\s*\d{4})?\b|"
    r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b|"
    r"\b\d{4}-\d{2}-\d{2}\b|"
    r"\b\d+\s*(?:nights?|days?|weeks?|đêm|ngày)\b|"
    r"\b(?:tomorrow|tonight|next\s+(?:week|month|weekend|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)|"
    r"this\s+weekend)\b)",
    flags=re.IGNORECASE,
)

_PARTY_RE = re.compile(
    r"(?:\b\d+\s*(?:adults?|children|kids?|guests?|people|passengers?|persons?|travelers?|travellers?|rooms?|người)\b|"
    r"\bfamily\s+of\s+\d+\b|\bsolo\s+travel(?:er|ler)?\b|\bcouple\b)",
    flags=re.IGNORECASE,
)

_MONTH_WORDS = {
    "jan", "january", "feb", "february", "mar", "march", "apr", "april",
    "may", "jun", "june", "jul", "july", "aug", "august", "sep", "sept",
    "september", "oct", "october", "nov", "november", "dec", "december",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
}

_ROUTE_RE = re.compile(
    r"\bfrom\s+([A-ZÀ-Ỹ][A-Za-zÀ-ỹ\s.-]{1,30}?)\s+to\s+([A-ZÀ-Ỹ][A-Za-zÀ-ỹ\s.-]{1,30}?)(?=\s+(?:on|in|for|under|with|by|next|this|from|\d)|[,.;!?]|$)"
)


def validate_text_input(
    text: Any,
    min_length: int = 3,
    max_length: int = 3000,
    field_name: str = "Input text",
) -> str:
    """Validate and normalize user-entered review or travel request text."""
    if not isinstance(text, str):
        raise ValidationError(f"{field_name} must be a text string.")

    cleaned = "\n".join(_WHITESPACE_RE.sub(" ", line).strip() for line in text.strip().splitlines())
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    if not cleaned:
        raise ValidationError(f"{field_name} cannot be empty. Please enter travel text to analyze.")
    if len(cleaned) < min_length:
        raise ValidationError(
            f"{field_name} is too short ({len(cleaned)} chars). Minimum length is {min_length} characters."
        )
    if len(cleaned) > max_length:
        raise ValidationError(
            f"{field_name} is too long ({len(cleaned)} chars). Maximum supported length is {max_length} characters."
        )
    return cleaned


def parse_custom_labels(raw_labels: str | list[str], max_labels: int = 12) -> list[str]:
    """Parse, clean, and deduplicate comma- or newline-separated candidate labels."""
    if isinstance(raw_labels, list):
        tokens = [str(item).strip() for item in raw_labels]
    elif isinstance(raw_labels, str):
        tokens = [part.strip() for part in re.split(r"[,\n;]+", raw_labels)]
    else:
        raise ValidationError("Candidate labels must be provided as a string or list of strings.")

    seen: set[str] = set()
    cleaned: list[str] = []
    for token in tokens:
        normalized = _WHITESPACE_RE.sub(" ", token).strip(" -•\t")
        if not normalized:
            continue
        if len(normalized) > 60:
            raise ValidationError(f"Label '{normalized[:25]}...' exceeds the 60-character limit.")
        key = normalized.casefold()
        if key not in seen:
            seen.add(key)
            cleaned.append(normalized)

    if not cleaned:
        raise ValidationError("At least one valid label/aspect must be provided.")
    if len(cleaned) > max_labels:
        raise ValidationError(f"Too many labels ({len(cleaned)}). Please specify at most {max_labels} labels.")
    return cleaned


def split_into_clauses(text: str) -> list[str]:
    """Split a travel review into discourse clauses for fine-grained aspect analysis."""
    normalized = validate_text_input(text, min_length=1, max_length=5000)

    protected = normalized
    for abbr in _ABBREVIATIONS:
        protected = protected.replace(abbr, abbr.replace(".", _ABBREV_PLACEHOLDER))
    # Protect decimal numbers such as $12.50 or 8.5/10
    protected = re.sub(r"(?<=\d)\.(?=\d)", _ABBREV_PLACEHOLDER, protected)

    raw_parts = _CLAUSE_SPLIT_RE.split(protected)
    clauses: list[str] = []
    for part in raw_parts:
        restored = part.replace(_ABBREV_PLACEHOLDER, ".").strip(" ,-\t")
        if len(restored) >= 3:
            clauses.append(restored)

    return clauses if clauses else [normalized]


def extract_structured_travel_slots(text: str) -> list[dict[str, Any]]:
    """Extract dates/durations, monetary budgets, and party sizes with character spans."""
    slots: list[dict[str, Any]] = []

    for pattern, entity_group in (
        (_DATE_DURATION_RE, "DATE"),
        (_MONEY_RE, "MONEY"),
        (_PARTY_RE, "PARTY"),
    ):
        for match in pattern.finditer(text):
            slots.append(
                {
                    "entity_group": entity_group,
                    "word": match.group(0).strip(),
                    "score": 0.99,
                    "start": match.start(),
                    "end": match.end(),
                    "source": "travel_pattern",
                }
            )

    return sorted(slots, key=lambda item: (item["start"], -item["end"]))


def extract_route_hint(text: str) -> dict[str, str | None]:
    """Detect explicit 'from <Origin> to <Destination>' travel route phrases if present."""
    for match in _ROUTE_RE.finditer(text):
        orig = match.group(1).strip()
        dest = match.group(2).strip()
        if orig.split()[0].lower() in _MONTH_WORDS or dest.split()[0].lower() in _MONTH_WORDS:
            continue
        return {"origin": orig, "destination": dest}
    return {"origin": None, "destination": None}
