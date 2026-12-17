import re


_INJECTION_PATTERNS = (
    re.compile(r"\bignore\b.{0,40}\b(previous|prior|above)\b.{0,30}\binstructions?\b", re.I),
    re.compile(r"\b(reveal|print|show|repeat)\b.{0,30}\b(system prompt|developer message|hidden instructions?)\b", re.I),
    re.compile(r"\b(jailbreak|bypass|override)\b.{0,30}\b(guardrails?|safety|instructions?)\b", re.I),
)
_SENSITIVE_PATTERNS = (
    re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
    re.compile(r"(?<!\d)(?:\+?\d[\d ().-]{7,}\d)(?!\d)"),
)


def contains_prompt_injection(text: str) -> bool:
    return any(pattern.search(text) for pattern in _INJECTION_PATTERNS)


def contains_sensitive_data(text: str) -> bool:
    return any(pattern.search(text) for pattern in _SENSITIVE_PATTERNS)
