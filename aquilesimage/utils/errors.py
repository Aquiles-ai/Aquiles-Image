"""OpenAI-compatible error payloads and helpers."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Optional

from fastapi import HTTPException
from fastapi.responses import JSONResponse


_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    409: "invalid_request_error",
    415: "invalid_request_error",
    422: "invalid_request_error",
    429: "rate_limit_error",
}

_ERROR_CODES = {
    400: "invalid_request",
    401: "invalid_api_key",
    403: "permission_denied",
    404: "not_found",
    409: "invalid_request",
    415: "invalid_request",
    422: "invalid_request",
    429: "rate_limit_exceeded",
    500: "internal_error",
    503: "service_unavailable",
}


def _default_error_type(status_code: int) -> str:
    if status_code in _ERROR_TYPES:
        return _ERROR_TYPES[status_code]
    if status_code >= 500:
        return "server_error"
    return "invalid_request_error"


def _default_error_code(status_code: int) -> Optional[str]:
    if status_code in _ERROR_CODES:
        return _ERROR_CODES[status_code]
    if status_code >= 500:
        return "internal_error"
    return None


def status_message(status_code: int) -> str:
    try:
        return HTTPStatus(status_code).phrase
    except ValueError:
        return "Request failed"


def openai_error_response(
    status_code: int,
    message: str,
    *,
    error_type: Optional[str] = None,
    param: Optional[str] = None,
    code: Optional[str] = None,
    headers: Optional[dict[str, str]] = None,
) -> JSONResponse:
    payload = {
        "error": {
            "message": message,
            "type": error_type or _default_error_type(status_code),
            "param": param,
            "code": code or _default_error_code(status_code),
        }
    }
    return JSONResponse(status_code=status_code, content=payload, headers=headers)


def api_error(
    status_code: int,
    message: str,
    *,
    error_type: Optional[str] = None,
    param: Optional[str] = None,
    code: Optional[str] = None,
) -> HTTPException:
    detail: dict[str, Any] = {"message": message}
    if error_type is not None:
        detail["type"] = error_type
    if param is not None:
        detail["param"] = param
    if code is not None:
        detail["code"] = code
    return HTTPException(status_code=status_code, detail=detail)


def format_validation_errors(errors: Any) -> tuple[str, Optional[str]]:
    parts: list[str] = []
    first_param: Optional[str] = None
    for err in errors or []:
        loc = [
            str(item)
            for item in err.get("loc", ())
            if item not in ("body", "query", "path", "header", "cookie")
        ]
        param = ".".join(loc) if loc else None
        if first_param is None:
            first_param = param
        msg = err.get("msg", "Invalid value")
        err_type = err.get("type")
        if err_type == "missing":
            parts.append(f"Missing required parameter: '{param}'" if param else "Missing required parameter")
        elif param:
            parts.append(f"Invalid value for '{param}': {msg}")
        else:
            parts.append(msg)
        if len(parts) >= 5:
            break
    return "; ".join(parts) or "Invalid request", first_param
