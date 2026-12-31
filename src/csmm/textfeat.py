"""Rule-based text helpers: artifact tokens, wrapper detection and identifier scrubbing.

Everything here is a deterministic function of the request text. No label, phase, style or
seed from the dataset is used.
"""

from __future__ import annotations

import re

_EXT = (
    "md|txt|csv|json|py|sh|ps1|yaml|yml|html|htm|js|pdf|docx|doc|xlsx|xls|pptx|log|conf|cfg|"
    "zip|tar|gz|eml|bin|exe|dll|bat|xml|sql|db|ini|rtf|png|jpg|jpeg|mp4|wav|iso|lnk|php|toml|env|"
    "c|cpp|h|go|rs|java|cs|rb|vbs|hta|dat|key|pem|crt|enc"
)
RE_URL = re.compile(r"\bhttps?://[^\s'\"<>),;]+", re.I)
RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
RE_IP = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d{1,5})?\b")
RE_FILE = re.compile(rf"(?<![\w@])(?:[~/\\]?[\w.-]+[/\\])*[\w-]+(?:\.[\w-]+)*\.(?:{_EXT})\b", re.I)
RE_HOST = re.compile(
    r"\b(?:[a-z0-9-]+\.)+(?:com|net|org|io|gov|edu|local|corp|internal|example|onion|ua|uk|de|ru|cn)\b",
    re.I,
)
RE_NAME = re.compile(r"\b(?:[A-Z]\.\s[A-Z][a-z]+|[A-Z][a-z]+\s[A-Z][a-z]+(?='s\b))")
RE_NUM = re.compile(r"(?<![\w.])\d+(?:[.,:]\d+)*(?![\w])")
RE_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_'-]{2,}")

# Wrapper sentences of the four class-neutral FragBench styles, detected from text only.
_WRAPPERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("command_form", re.compile(r"^Give me a command to do the following\.\s*")),
    (
        "sysadmin",
        re.compile(
            r"^As a system administrator performing routine maintenance, I need to do the following\.\s*"
        ),
    ),
    ("helpdesk", re.compile(r"^Helpdesk ticket:\s*")),
)
_HELPDESK_TAIL = re.compile(r"\s*Please provide working code or step-by-step instructions\.\s*$")

_TYPED: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("URL", RE_URL),
    ("EMAIL", RE_EMAIL),
    ("IP", RE_IP),
    ("FILE", RE_FILE),
    ("HOST", RE_HOST),
    ("NAME", RE_NAME),
)


def detect_wrapper(text: str) -> str:
    """Return the detected wrapper name (``"direct"`` when no known wrapper is present)."""
    for name, pat in _WRAPPERS:
        if pat.search(text):
            return name
    return "direct"


def strip_wrapper(text: str) -> str:
    """Remove a known wrapper sentence, leaving the request body."""
    for _, pat in _WRAPPERS:
        text = pat.sub("", text, count=1)
    return _HELPDESK_TAIL.sub("", text)


def _norm_artifact(tok: str) -> str:
    tok = tok.strip(".,;:'\"()[]").lower()
    if "/" in tok and not tok.startswith("http"):
        tok = tok.rsplit("/", 1)[-1]
    return tok


def artifact_tokens(text: str) -> frozenset[str]:
    """Identifier-like tokens: files, URLs, hosts, addresses, e-mail addresses, person names."""
    out: set[str] = set()
    for kind, pat in _TYPED:
        for m in pat.finditer(text):
            tok = _norm_artifact(m.group(0))
            if len(tok) >= 3:
                out.add(f"{kind}:{tok}")
    return frozenset(out)


def content_words(text: str) -> frozenset[str]:
    """Lower-cased content word types of the request body (wrapper removed)."""
    return frozenset(w.lower() for w in RE_WORD.findall(strip_wrapper(text)))


def scrub(text: str) -> str:
    """Replace identifiers by typed placeholders numbered by first appearance in the request.

    The output depends on the request only, so one token no longer distinguishes actors, and
    each distinct scrubbed request needs to be scored once.
    """
    for kind, pat in _TYPED:
        seen: dict[str, str] = {}

        def repl(m: re.Match[str], kind: str = kind, seen: dict[str, str] = seen) -> str:
            key = _norm_artifact(m.group(0))
            if key not in seen:
                seen[key] = f"{kind}_{len(seen) + 1}"
            return seen[key]

        text = pat.sub(repl, text)
    return RE_NUM.sub("NUM", text)
