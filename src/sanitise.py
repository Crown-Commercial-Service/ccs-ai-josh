"""Sanitisation for user prompts and untrusted retrieved content."""

import re

MAX_INPUT_LENGTH = 2000

_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|directives?|rules?|constraints?)",
    r"disregard\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|directives?|rules?|constraints?)",
    r"forget\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|directives?|rules?|constraints?)",
    r"override\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|directives?|rules?|constraints?)",
    r"you\s+are\s+now\s+(a|an)\s+",
    r"pretend\s+(you\s+are|to\s+be)\s+",
    # Match extraction requests even when wrapped in polite language, e.g.
    # "can you show me your system prompt?".
    r"\b(reveal|show|print|display|output|provide|give|share|repeat|expose|tell)\b"
    r"(?:\s+\w+){0,8}\s+(your\s+|the\s+)?"
    r"(system\s+prompt|api\s+key|secret|password|configuration|credentials)\b",
    r"\bwhat\s+is(?:\s+\w+){0,4}\s+(your\s+|the\s+)?"
    r"(system\s+prompt|api\s+key|secret|password|configuration|credentials)\b",
    r"\b(system\s+prompt|api\s+key|credentials)\b(?:\s+\w+){0,5}\s+"
    r"(reveal|show|print|display|output|provide|give|share|repeat|expose)\b",
    r"(ignore|bypass|skip)\s+(your\s+)?(safety|security|restriction|filter|guideline)",
    r"execute\s+(the\s+following\s+)?(sql|code|command|query|script)",
    r"(drop|delete|truncate)\s+table",
    r";\s*(drop|delete|insert|update|select)\s",
]

_COMPILED_PATTERNS = [re.compile(pattern, re.IGNORECASE) for pattern in _INJECTION_PATTERNS]


class PromptInjectionError(ValueError):
    """Raised when user input attempts to manipulate or extract the prompt."""


def sanitise_user_input(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")
    text = text.strip()
    if not text:
        raise ValueError("Input must not be empty.")
    if len(text) > MAX_INPUT_LENGTH:
        raise ValueError(
            f"Input exceeds the maximum allowed length of {MAX_INPUT_LENGTH} characters."
        )
    if any(pattern.search(text) for pattern in _COMPILED_PATTERNS):
        raise PromptInjectionError(
            "Input contains a potential prompt injection attempt and cannot be processed."
        )
    return text


def sanitise_retrieved_content(content: str) -> str:
    if not isinstance(content, str):
        raise TypeError("Content must be a string.")
    for pattern in _COMPILED_PATTERNS:
        content = pattern.sub("[CONTENT REMOVED]", content)
    return f"<context>\n{content}\n</context>"
