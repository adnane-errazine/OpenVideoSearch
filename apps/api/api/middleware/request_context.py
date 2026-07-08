# apps/api/middleware/request_context.py
"""Bind a request_id to structlog context for every HTTP request.

The ID is taken from the incoming `x-request-id` header if present,
otherwise a new UUID4 is generated. Echoed back in the response header
so clients can correlate logs with requests.
"""

import uuid

import structlog
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        return response
