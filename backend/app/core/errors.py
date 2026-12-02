"""Structured API errors (docs/API_CONTRACT.md section 7).

Every error the client sees has the same shape::

    {"error": {"code": "FILE_TOO_LARGE", "message": "...", "details": null}}

so the frontend only needs one code path to render failures.
"""
from __future__ import annotations

import logging

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("roadwatch.errors")


class ErrorCodes:
    """Stable, machine-readable error codes used across API and jobs."""

    UNSUPPORTED_MEDIA_TYPE = "UNSUPPORTED_MEDIA_TYPE"
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    INVALID_MEDIA_FILE = "INVALID_MEDIA_FILE"
    MODEL_NOT_AVAILABLE = "MODEL_NOT_AVAILABLE"
    JOB_NOT_FOUND = "JOB_NOT_FOUND"
    JOB_PROCESSING_FAILED = "JOB_PROCESSING_FAILED"
    STORAGE_ERROR = "STORAGE_ERROR"
    INVALID_PARAMETER = "INVALID_PARAMETER"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    NOT_FOUND = "NOT_FOUND"
    INTERNAL_ERROR = "INTERNAL_ERROR"
    FEATURE_NOT_IMPLEMENTED = "FEATURE_NOT_IMPLEMENTED"


class AppError(Exception):
    """Expected, user-facing failure with a stable code and HTTP status."""

    def __init__(self, code: str, message: str, status: int = 400, details: object = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.details = details

    def to_payload(self) -> dict:
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "details": self.details,
            }
        }


# Map plain HTTP status codes to a code when we only have a status.
_STATUS_CODES = {
    400: ErrorCodes.INVALID_PARAMETER,
    401: "UNAUTHORIZED",
    403: "FORBIDDEN",
    404: ErrorCodes.NOT_FOUND,
    405: "METHOD_NOT_ALLOWED",
    409: "CONFLICT",
    413: ErrorCodes.FILE_TOO_LARGE,
    415: ErrorCodes.UNSUPPORTED_MEDIA_TYPE,
    422: ErrorCodes.VALIDATION_ERROR,
    429: "TOO_MANY_REQUESTS",
    500: ErrorCodes.INTERNAL_ERROR,
    503: "SERVICE_UNAVAILABLE",
}


async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    return JSONResponse(status_code=exc.status, content=exc.to_payload())


async def http_exception_handler(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    detail = exc.detail
    message = detail if isinstance(detail, str) else "Request failed."
    code = _STATUS_CODES.get(exc.status_code, "HTTP_ERROR")
    payload = {"error": {"code": code, "message": message, "details": None}}
    return JSONResponse(status_code=exc.status_code, content=payload, headers=exc.headers)


async def validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    details = [
        {"loc": list(err.get("loc", ())), "msg": err.get("msg", ""), "type": err.get("type", "")}
        for err in exc.errors()
    ]
    payload = {
        "error": {
            "code": ErrorCodes.VALIDATION_ERROR,
            "message": "Some fields are invalid. Check the details and try again.",
            "details": details,
        }
    }
    return JSONResponse(status_code=422, content=payload)


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    # Log the traceback for us; never leak internals to the client.
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    payload = {
        "error": {
            "code": ErrorCodes.INTERNAL_ERROR,
            "message": "An unexpected server error occurred. Check the backend logs.",
            "details": None,
        }
    }
    return JSONResponse(status_code=500, content=payload)


def register_exception_handlers(app) -> None:
    """Attach the error envelope handlers to a FastAPI app."""
    app.add_exception_handler(AppError, app_error_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
