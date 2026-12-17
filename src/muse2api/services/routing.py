"""Per-request account routing.

A client may pin one request to an account with the ``X-Muse-Account`` header
(account id or label). Pure ASGI so the context var is set in the same context
the route and its background tasks run in.
"""

from __future__ import annotations

from contextvars import ContextVar

from starlette.types import ASGIApp, Receive, Scope, Send

pinned_account: ContextVar[str | None] = ContextVar("pinned_account", default=None)

HEADER = b"x-muse-account"


class AccountPinMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        raw = next((v for k, v in scope.get("headers", []) if k == HEADER), b"")
        try:
            value = raw.decode("utf-8").strip()
        except UnicodeDecodeError:
            value = raw.decode("latin-1").strip()
        token = pinned_account.set(value or None)
        try:
            await self.app(scope, receive, send)
        finally:
            pinned_account.reset(token)
