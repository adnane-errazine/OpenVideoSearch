"""JWT session middleware — validates the session cookie on all /api/* routes."""

from jose import JWTError, jwt
from openvideosearch_core.config import get_settings
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

# Paths under /api/ that must be reachable WITHOUT a session — liveness/readiness probes
# (Docker/LB health checks) and API docs would otherwise get 401 when AUTH_ENABLED=true.
_AUTH_EXEMPT_PATHS = frozenset(
    {
        "/api/health",
        "/api/docs",
        "/api/openapi.json",
        "/api/redoc",
    }
)


class AuthMiddleware(BaseHTTPMiddleware):
    """Validates the 'session' JWT cookie on all /api/* routes (except the exempt allowlist)."""

    async def dispatch(self, request: Request, call_next):
        settings = get_settings()

        path = request.url.path

        # Pass through non-API paths (UI, static files) and the unauthenticated allowlist.
        if not path.startswith("/api/") or path in _AUTH_EXEMPT_PATHS:
            return await call_next(request)

        token = request.cookies.get("session")
        if not token:
            return JSONResponse({"detail": "Not authenticated"}, status_code=401)

        try:
            payload = jwt.decode(token, settings.jwt_secret, algorithms=["HS256"])
        except JWTError:
            return JSONResponse({"detail": "Invalid or expired session"}, status_code=401)

        # A signed-but-malformed token (no `sub`) is an invalid session, not a 500.
        user_id = payload.get("sub")
        if not user_id:
            return JSONResponse({"detail": "Invalid session"}, status_code=401)
        request.state.user_id = user_id

        return await call_next(request)
