"""PII detection with optional reversible tokenization."""

import hashlib
import re
import secrets
import unicodedata
from dataclasses import dataclass

_EMAIL = re.compile(r"\b([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})\b")
_PHONE = re.compile(r"(?<!\w)(?:\+1[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]\d{3}[\s.\-]\d{4}(?!\w)")
_SSN = re.compile(r"(?<!\d)(\d{3}-\d{2}-\d{4})(?!\d)")
_CARD_GROUPED = re.compile(r"(?<!\d)((?:\d{4}[\s-]){3}\d{4})(?!\d)")
_CARD_PLAIN = re.compile(r"(?<!\d)(\d{13,19})(?!\d)")
_ACCOUNT = re.compile(r"(?i)\b(?:account|acct)\s*(?:number|no\.?|#)?\s*[:#]?\s*(\d{6,17})\b")
_TOKEN = re.compile(r"\[\[PII:([a-z_]+):(\d+):([0-9a-f]{16})\]\]")

_PRIORITY = {
    "credit_card": 0,
    "ssn": 1,
    "email": 2,
    "account_number": 3,
    "phone": 4,
}


@dataclass(frozen=True, slots=True)
class PiiSpan:
    start: int
    end: int
    kind: str
    value: str


class PiiVault:
    """Per-request map from placeholder tokens back to original values."""

    def __init__(self) -> None:
        self._values: dict[str, tuple[str, str]] = {}
        self._counts: dict[str, int] = {}
        self._nonce = secrets.token_hex(8)

    def put(self, kind: str, value: str) -> str:
        self._counts[kind] = self._counts.get(kind, 0) + 1
        token = f"[[PII:{kind}:{self._counts[kind]}:{self._nonce}]]"
        self._values[token] = (kind, value)
        return token

    def fingerprint(self) -> str:
        """Stable id for the values replaced in this request.

        The token nonce changes every request, so the hash is the kind and
        the value. Two prompts that redact to the same placeholder shape still
        need different cache entries when the values differ.
        """

        if not self._values:
            return ""
        rows = [f"{index}\0{kind}\0{value}" for index, (kind, value) in enumerate(self._values.values())]
        return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()

    def canonical(self, text: str) -> str:
        """Drop the nonce so cache embeddings of the same redaction still match."""

        def replace(match: re.Match[str]) -> str:
            stored = self._values.get(match.group(0))
            if stored is None:
                return match.group(0)
            kind, _value = stored
            return f"[[PII:{kind}:{match.group(2)}]]"

        return _TOKEN.sub(replace, text)

    def render(self, text: str, reversible: set[str]) -> str:
        def replace(match: re.Match[str]) -> str:
            token = match.group(0)
            stored = self._values.get(token)
            if stored is None:
                return token
            kind, value = stored
            if kind in reversible:
                return value
            return f"[REDACTED:{kind}]"

        return _TOKEN.sub(replace, text)


def luhn_ok(number: str) -> bool:
    digits = [int(char) for char in number if char.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for index, digit in enumerate(reversed(digits)):
        if index % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def detect_pii(text: str) -> list[PiiSpan]:
    scan, origins = _scan_view(text)
    spans: list[PiiSpan] = []
    spans.extend(_spans(_EMAIL, scan, "email", text, origins))
    spans.extend(_spans(_PHONE, scan, "phone", text, origins))
    spans.extend(_spans(_SSN, scan, "ssn", text, origins))
    spans.extend(_card_spans(scan, text, origins))
    spans.extend(_spans(_ACCOUNT, scan, "account_number", text, origins))
    spans.sort(key=lambda span: (span.start, _PRIORITY.get(span.kind, 9), -(span.end - span.start)))
    kept: list[PiiSpan] = []
    cursor = -1
    for span in spans:
        if span.start < cursor:
            continue
        kept.append(span)
        cursor = span.end
    return kept


def redact(text: str, vault: PiiVault) -> tuple[str, tuple[str, ...]]:
    spans = detect_pii(text)
    if not spans:
        return text, ()
    pieces: list[str] = []
    cursor = 0
    kinds: list[str] = []
    for span in spans:
        pieces.append(text[cursor : span.start])
        pieces.append(vault.put(span.kind, span.value))
        kinds.append(span.kind)
        cursor = span.end
    pieces.append(text[cursor:])
    return "".join(pieces), tuple(kinds)


def _scan_view(text: str) -> tuple[str, list[int]]:
    """Return a compatibility view of ``text`` and the source index of each scan character.

    Format characters (zero-width spaces, soft hyphens, bidi marks) split a
    digit run or an address so the raw patterns miss. NFKC folds fullwidth
    letters, digits, and punctuation onto the forms those patterns expect.
    Spans found here are mapped back through ``origins`` before redaction.
    """

    chars: list[str] = []
    origins: list[int] = []
    for index, char in enumerate(text):
        if unicodedata.category(char) == "Cf":
            continue
        for item in unicodedata.normalize("NFKC", char):
            chars.append(item)
            origins.append(index)
    return "".join(chars), origins


def _origin_span(origins: list[int], start: int, end: int) -> tuple[int, int]:
    return origins[start], origins[end - 1] + 1


def _spans(
    pattern: re.Pattern[str],
    scan: str,
    kind: str,
    original: str,
    origins: list[int],
) -> list[PiiSpan]:
    found: list[PiiSpan] = []
    for match in pattern.finditer(scan):
        group = 1 if match.lastindex else 0
        start, end = _origin_span(origins, match.start(group), match.end(group))
        found.append(PiiSpan(start, end, kind, original[start:end]))
    return found


def _card_spans(scan: str, original: str, origins: list[int]) -> list[PiiSpan]:
    found: list[PiiSpan] = []
    for pattern in (_CARD_GROUPED, _CARD_PLAIN):
        for match in pattern.finditer(scan):
            value = match.group(1)
            if luhn_ok(value):
                start, end = _origin_span(origins, match.start(1), match.end(1))
                found.append(PiiSpan(start, end, "credit_card", original[start:end]))
    return found
