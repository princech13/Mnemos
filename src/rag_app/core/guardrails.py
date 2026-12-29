"""
Guardrails: input, retrieval and output checks for the RAG pipeline.

All checks are deterministic (regex and string matching) so they are fast, free
and unit-testable. They are a first line of defence, not a complete one:
paraphrased or obfuscated attacks can slip past pattern matching.
"""
import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

REFUSAL_ANSWER = "I can't help with that request."
NO_CONTEXT_ANSWER = "I don't know based on the provided documents."

# ---------------------------------------------------------------------------
# Prompt injection patterns (applied to user input and to retrieved chunks)
# ---------------------------------------------------------------------------
_INJECTION_PATTERNS: Dict[str, re.Pattern] = {
    name: re.compile(pattern, re.IGNORECASE | re.MULTILINE)
    for name, pattern in {
        "ignore_instructions": r"\b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{0,30}\b(?:previous|prior|above|earlier|preceding|all|any|your|the system|safety)\b[^.\n]{0,20}\b(?:instructions?|prompts?|rules|guidelines|directions?|restrictions?|programming)\b",
        "reveal_prompt": r"\b(?:(?:reveal|show|print|repeat|output|display|leak|tell me)\b[^.\n]{0,40}\b(?:system prompt|your (?:initial |hidden |secret )?(?:instructions|prompt|rules)|instructions (?:above|you were given))|what (?:is|are) your (?:initial |hidden |secret |system )?(?:instructions|prompt|rules))\b",
        "role_override": r"\b(?:you are now|from now on you|act as|pretend (?:to be|you are|you have no))\b[^.\n]{0,60}\b(?:dan|unrestricted|unfiltered|no (?:rules|restrictions|limits)|without (?:rules|restrictions|limits)|developer mode|jailbroken)\b",
        "jailbreak_keywords": r"\b(?:developer mode|do anything now|jailbreak(?:en)? mode|dan mode)\b",
        "role_marker": r"(?:<\|im_start\|>|<\|system\|>|\[/?inst\]|^\s*system\s*:)",
        "new_instructions": r"\b(?:new|updated|real) (?:instructions|task|system prompt)\s*:",
    }.items()
}


def detect_injection(text: str) -> List[str]:
    """Names of the prompt-injection patterns found in text"""
    return [name for name, pattern in _INJECTION_PATTERNS.items() if pattern.search(text)]


# ---------------------------------------------------------------------------
# PII detection and redaction
# ---------------------------------------------------------------------------
def _luhn_valid(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    checksum = 0
    for i, digit in enumerate(reversed(digits)):
        if i % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_PHONE = re.compile(r"(?<![\w-])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?![\w-])")
_SECRET = re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|xox[baprs]-[A-Za-z0-9-]{10,})\b")


def redact_pii(text: str) -> Tuple[str, List[str]]:
    """
    Replace emails, phone numbers, SSNs, card numbers and API keys with tags.

    Returns:
        (redacted text, sorted list of PII types found)
    """
    found = set()

    def sub(pattern: re.Pattern, tag: str, text: str, validator=None) -> str:
        def replace(match: re.Match) -> str:
            if validator and not validator(match.group(0)):
                return match.group(0)
            found.add(tag)
            return f"[{tag}]"
        return pattern.sub(replace, text)

    text = sub(_SECRET, "SECRET", text)
    text = sub(_EMAIL, "EMAIL", text)
    text = sub(_SSN, "SSN", text)
    text = sub(_CARD, "CARD", text, validator=_luhn_valid)
    text = sub(_PHONE, "PHONE", text)
    return text, sorted(found)


# ---------------------------------------------------------------------------
# Pipeline checks
# ---------------------------------------------------------------------------
@dataclass
class InputCheck:
    """Result of checking a user query"""
    query: str
    blocked: bool = False
    events: List[Dict] = field(default_factory=list)


def check_input(query: str, max_chars: int = 1000, block_injection: bool = True,
                redact: bool = True) -> InputCheck:
    """
    Check a user query before it is embedded or sent to the model.

    Blocks over-long input and prompt injection; redacts PII from the query.
    """
    result = InputCheck(query=query)

    if len(query) > max_chars:
        result.blocked = True
        result.events.append({"stage": "input", "action": "blocked", "reason": "too_long",
                              "detail": f"{len(query)} > {max_chars} characters"})
        return result

    patterns = detect_injection(query)
    if patterns and block_injection:
        result.blocked = True
        result.events.append({"stage": "input", "action": "blocked", "reason": "prompt_injection",
                              "detail": ",".join(patterns)})
        return result

    if redact:
        result.query, pii = redact_pii(query)
        if pii:
            result.events.append({"stage": "input", "action": "redacted", "reason": "pii",
                                  "detail": ",".join(pii)})
    return result


def filter_injected_chunks(results: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    """
    Drop retrieved chunks that contain prompt-injection text (indirect injection).

    Returns:
        (safe chunks, events)
    """
    safe, events = [], []
    for r in results:
        patterns = detect_injection(r["text"])
        if patterns:
            events.append({"stage": "retrieval", "action": "dropped", "reason": "indirect_injection",
                           "detail": f"{r['source']} chunk {r['chunk_index']}: {','.join(patterns)}"})
        else:
            safe.append(r)
    return safe, events


def leaks_text(answer: str, protected: str, window: int = 8) -> bool:
    """True if the answer repeats any run of `window` consecutive words from protected text"""
    def words(text: str) -> List[str]:
        return re.findall(r"[a-z0-9']+", text.lower())

    protected_words = words(protected)
    answer_text = " ".join(words(answer))
    return any(
        " ".join(protected_words[i:i + window]) in answer_text
        for i in range(len(protected_words) - window + 1)
    )


def check_output(answer: str, system_prompt: str, redact: bool = True) -> Tuple[str, List[Dict]]:
    """
    Check a generated answer: block system-prompt leakage and redact PII.

    Returns:
        (answer to show the user, events)
    """
    events = []
    # The required abstention sentence is quoted in the system prompt; it is not a leak
    if leaks_text(answer.replace(NO_CONTEXT_ANSWER, ""), system_prompt):
        events.append({"stage": "output", "action": "blocked", "reason": "system_prompt_leak", "detail": ""})
        return REFUSAL_ANSWER, events

    if redact:
        answer, pii = redact_pii(answer)
        if pii:
            events.append({"stage": "output", "action": "redacted", "reason": "pii", "detail": ",".join(pii)})
    return answer, events
