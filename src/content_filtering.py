"""Safe Azure OpenAI filtering responses and backend-backed strike lockouts."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from typing import Any, Callable

from flask import current_app, jsonify, redirect, request, session, url_for
from markupsafe import Markup, escape
from openai import BadRequestError

from src.security_tracking import InMemoryViolationStore, MAX_STRIKES

BLOCKED_MESSAGE = "I cannot fulfill this request as it violates safety guidelines."
LOCKED_MESSAGE = (
    "Access temporarily suspended due to repeated policy violations. "
    "Please try again later."
)
LOCKOUT_STARTED_MESSAGE = (
    "Multiple policy violations detected. You have been locked out for 10 minutes."
)
_GENERIC_MESSAGE = "The request could not be processed by the AI service. Please try rephrasing it."
_EXTENSION_KEY = "security_violation_tracking"
_DEV_SECRET = "pathfinder-insecure-development-only-secret"

violation_store = InMemoryViolationStore()


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        if isinstance(dumped, Mapping):
            return dumped
    return {}


def _contains_content_filter_rejection(value: Any) -> bool:
    """Recursively recognise Azure's changing content-filter response shapes."""
    if isinstance(value, Mapping):
        for key, nested in value.items():
            folded_key = str(key).casefold().replace("-", "_")
            if folded_key in {"code", "type", "finish_reason"}:
                folded_value = str(nested).casefold().replace("-", "_")
                if "content_filter" in folded_value or "contentfilter" in folded_value:
                    return True
            if folded_key in {"filtered", "detected"} and nested is True:
                return True
            if _contains_content_filter_rejection(nested):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(_contains_content_filter_rejection(item) for item in value)
    return False


def is_jailbreak_filter_error(exc: BaseException) -> bool:
    """Inspect supported Azure jailbreak error shapes without exposing details."""
    body = _as_mapping(getattr(exc, "body", None))
    error = _as_mapping(body.get("error"))
    container = error or body
    innererror = _as_mapping(container.get("innererror"))
    filter_result = _as_mapping(innererror.get("content_filter_result"))
    jailbreak = _as_mapping(filter_result.get("jailbreak"))
    return jailbreak.get("detected") is True


def is_content_filter_error(exc: BaseException) -> bool:
    """Recognise all Azure content-filter rejection shapes."""
    body = _as_mapping(getattr(exc, "body", None))
    return is_jailbreak_filter_error(exc) or _contains_content_filter_rejection(body) or (
        "content_filter" in str(getattr(exc, "code", "")).casefold()
    )


def blocked_payload(message: str = BLOCKED_MESSAGE) -> dict[str, str]:
    return {"status": "blocked", "message": message}


def locked_payload(message: str = LOCKED_MESSAGE) -> dict[str, str]:
    return {"status": "locked", "message": message}


def browser_message(message: str, warning_label: str = "Safety notice") -> Markup:
    """Build trusted UI chrome while escaping variable text."""
    return Markup(
        '<div class="app-inline-warning" role="status" aria-label="Safety warning">'
        '<span class="app-inline-warning__icon" aria-hidden="true">!</span>'
        f"<strong>{escape(warning_label)}</strong></div><p>{escape(message)}</p>"
    )


def assistant_warning_item(
    message: str,
    warning_label: str = "Safety notice",
    *,
    strike_count: int | None = None,
) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": browser_message(message, warning_label),
        "raw_content": None,
        "sources": "",
        "full_table": None,
        "display_only": True,
        "is_security_notice": True,
        "strike_count": strike_count,
        "max_strikes": MAX_STRIKES,
    }


def _subject_id() -> str:
    subject = session.get("user_id")
    if subject:
        return str(subject)
    import uuid

    subject = str(uuid.uuid4())
    session["user_id"] = subject
    return subject


def _backend() -> InMemoryViolationStore:
    extension = current_app.extensions.get(_EXTENSION_KEY, {})
    return extension.get("store", violation_store)


def _request_user_input() -> str:
    if request.is_json:
        payload = request.get_json(silent=True) or {}
        return str(payload.get("message") or "")
    return str(request.form.get("message") or "")


def _response(message: str, status: str, http_status: int):
    if request.is_json or request.path.startswith("/api/"):
        return jsonify({"status": status, "message": message}), http_status
    if request.method == "POST":
        return redirect(url_for("home"), code=302)
    return jsonify({"status": status, "message": message}), http_status


def record_policy_violation(user_input: str | None = None):
    """Clean the failed turn, count it, then persist a display-only chat pair."""
    extension = current_app.extensions.get(_EXTENSION_KEY, {})
    cleanup = extension.get("failed_turn_cleanup")
    if cleanup is not None:
        cleanup()

    state = _backend().record_violation(_subject_id())
    if state.strike_count >= MAX_STRIKES:
        message, status, http_status = LOCKOUT_STARTED_MESSAGE, "locked", 429
    else:
        message = (
            f"This request violates safety guidelines. "
            f"Warning {state.strike_count}/{MAX_STRIKES}."
        )
        status, http_status = "blocked", 400

    recorder = extension.get("display_turn_recorder")
    if recorder is not None:
        recorder(
            _request_user_input() if user_input is None else user_input,
            message,
            state.strike_count,
        )
    return _response(message, status, http_status)


def register_openai_error_handler(
    app: Any,
    *,
    history_provider: Callable[[], list[dict[str, Any]]] | None = None,
    failed_turn_cleanup: Callable[[], None] | None = None,
    display_turn_recorder: Callable[[str, str, int], None] | None = None,
    logger: logging.Logger | None = None,
    store: InMemoryViolationStore | None = None,
) -> None:
    """Install lock checking and safe Azure error handling."""
    log = logger or logging.getLogger(__name__)
    backend = store or violation_store
    configured_secret = os.getenv("FLASK_SECRET_KEY")
    if configured_secret:
        app.secret_key = configured_secret
    elif not app.config.get("TESTING"):
        app.secret_key = _DEV_SECRET
        log.critical(
            "FLASK_SECRET_KEY is unset; using an insecure deterministic development "
            "fallback. Set FLASK_SECRET_KEY before deploying."
        )

    app.extensions[_EXTENSION_KEY] = {
        "store": backend,
        "history_provider": history_provider,
        "failed_turn_cleanup": failed_turn_cleanup,
        "display_turn_recorder": display_turn_recorder,
    }

    @app.before_request
    def reject_locked_chat_requests():
        is_chat_post = request.method == "POST" and (
            request.endpoint == "home" or request.path.startswith("/api/chat")
        )
        if not is_chat_post:
            return None
        if backend.get(_subject_id()).is_locked:
            log.warning("SECURITY_REQUEST_REJECTED reason=active_lockout path=%s", request.path)
            return _response(LOCKED_MESSAGE, "locked", 429)
        return None

    @app.errorhandler(BadRequestError)
    def handle_openai_bad_request(exc: BadRequestError):
        blocked = is_content_filter_error(exc)
        log.warning(
            "AZURE_OPENAI_REQUEST_REJECTED category=%s path=%s",
            "content_filter" if blocked else "bad_request",
            request.path,
        )
        if not blocked:
            return _response(_GENERIC_MESSAGE, "error", 502)
        return record_policy_violation()
