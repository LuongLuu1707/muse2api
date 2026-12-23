"""Facts about the muse.ai web app shared by all drivers.

Everything here was observed from the public web client and may change without
notice. Keep upstream-specific constants in this module so that a site update
is a one-file fix.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from collections.abc import Awaitable, Callable

import httpx

from ..drivers.base import SessionInfo
from ..errors import UpstreamAuthError, UpstreamError

SITE = "https://muse.ai"
NEW_THREAD_URL = f"{SITE}/thread/new"
SESSION_API = f"{SITE}/api/session"
VM_WAKE_API = f"{SITE}/api/hatch/vm/wake"

# Cookies that together make up a logged-in session.
# Cookies an account must have. As of 2026-10 muse.ai no longer sets hatch_gw /
# hatch_vml for every logged-in session, so they are optional: forwarded when
# present, but not required.
SESSION_COOKIES = ("hatch_sess", "hatch_native_auth_device")
OPTIONAL_SESSION_COOKIES = ("hatch_gw", "hatch_vml")

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/140.0.0.0 Safari/537.36"
)


# A wake request is only acknowledged with HTTP 200; the VM is up once the session
# endpoint reports it RUNNING. Poll that for at most this many seconds.
WAKE_CONFIRM_SECONDS = 20.0
WAKE_POLL_SECONDS = 2.0


def wake_confirm_seconds() -> float:
    """``MUSE2API_WAKE_CONFIRM_S`` (read here: config.py has no knob for it)."""
    try:
        return max(0.0, float(os.environ.get("MUSE2API_WAKE_CONFIRM_S", WAKE_CONFIRM_SECONDS)))
    except ValueError:
        return WAKE_CONFIRM_SECONDS


# How the assistant words "no video from this country" (seen 2026-12, English and
# Vietnamese). It often attaches a zoomed still as a "draft" video along with it.
_REGION_REFUSAL = re.compile(
    r"(?:\bnot |n['\u2019]t |\bun)(?:currently )?(?:available|supported|offered)\b[^.\n]{0,80}"
    r"\b(?:country|region)\b"
    r"|\bregion(?:al)?[ -](?:error|block|lock|restriction|unavailab)"
    r"|không (?:được )?(?:khả dụng|hỗ trợ|có sẵn)[^.\n]{0,80}(?:quốc gia|khu vực)", re.I)


# How it words the stand-in it makes from a still image.
_DRAFT = re.compile(r"\bdraft\b|animated still|still (?:image|version)|bản nháp|ảnh tĩnh", re.I)


def region_refusal(replies: list[str], *, has_media: bool) -> str | None:
    """The reply that refuses a video by country, or None.

    The assistant may report a region error and then get the video on a retry, so with
    media attached a refusal only counts when it is the last word or comes with talk of
    a draft."""
    hits = [i for i, text in enumerate(replies) if _REGION_REFUSAL.search(text or "")]
    if not hits:
        return None
    refusal, later = replies[hits[-1]], " ".join(replies[hits[-1] + 1:]).strip()
    if has_media and later and not _DRAFT.search(f"{refusal} {later}"):
        return None
    return refusal


# "That first try hit a region error, so I'm retrying the real video once now."
_RETRYING = re.compile(
    r"\bI(?:['\u2019]m| am) (?:now )?(?:retrying|trying (?:\w+ ){0,3}(?:again|once more))\b"
    r"|đang thử (?:\w+ ){0,3}lại", re.I)


def is_retrying(refusal: str) -> bool:
    """The refusal announces another try: the outcome is still open. The page can look idle
    between the two tries, so give the retry time before believing the refusal."""
    return bool(_RETRYING.search(refusal))


# "generation stopped because the 7-day video limit was reached, so no MP4 was produced."
_VIDEO_LIMIT = re.compile(
    r"\bvideo (?:generation |creation )?(?:limit|quota|allowance)\b"
    r"|(?:giới hạn|hạn mức|hết lượt) (?:tạo )?video", re.I)


def video_limit(replies: list[str]) -> str | None:
    """The reply that says the account's video allowance is used up, or None."""
    return next((t for t in reversed(replies) if _VIDEO_LIMIT.search(t or "")), None)


def cookie_header(cookies: dict[str, str]) -> str:
    return "; ".join(f"{k}={v}" for k, v in cookies.items() if v)


def missing_session_cookies(cookies: dict[str, str]) -> list[str]:
    return [name for name in SESSION_COOKIES if not cookies.get(name)]


def _merge_cookies(resp: httpx.Response, jar: dict[str, str], expires: dict[str, int]) -> None:
    for c in resp.cookies.jar:
        if c.value:
            jar[c.name] = c.value
        if c.expires:
            expires[c.name] = int(c.expires)


def _json_body(resp: httpx.Response) -> dict:
    if not resp.headers.get("content-type", "").startswith("application/json"):
        return {}
    try:
        body = resp.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


async def renew_session(
    cookies: dict[str, str],
    *,
    proxy: str | None = None,
    wake_vm: bool = True,
    timeout: float = 15.0,
    confirm_s: float | None = None,
    poll_s: float = WAKE_POLL_SECONDS,
    sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> SessionInfo:
    """Hit the session endpoint, which rotates short-lived cookies via Set-Cookie,
    and optionally wake the account's cloud workspace so the first request is fast.

    After the wake request, whatever it answered, the session endpoint is polled
    until it reports the VM ``RUNNING`` or ``confirm_s`` (default
    ``MUSE2API_WAKE_CONFIRM_S``, 20s) runs out. ``meta["vm_state_after"]`` is the
    last state seen while polling (None when no poll succeeded) and
    ``meta["vm_wake_ok"]`` is True for RUNNING, False for any other state seen, and
    None when no state was seen or it was ``UNKNOWN``. ``meta["vm_wake_http"]`` records the wake's own
    status code (or exception name) for diagnosis."""
    headers = {
        "User-Agent": USER_AGENT,
        "Origin": SITE,
        "Referer": NEW_THREAD_URL,
        "Accept": "application/json",
    }
    jar = dict(cookies)
    expires: dict[str, int] = {}
    async with httpx.AsyncClient(timeout=timeout, headers=headers, proxy=proxy) as client:
        resp = await client.get(SESSION_API, headers={"Cookie": cookie_header(jar)})
        if resp.status_code in (401, 403):
            raise UpstreamAuthError(f"session rejected by upstream (HTTP {resp.status_code})")
        if resp.status_code >= 400:
            raise UpstreamError(f"session endpoint returned HTTP {resp.status_code}")

        _merge_cookies(resp, jar, expires)
        body = _json_body(resp)
        # Persisted with the account, so keep only short strings.
        meta = {key: (str(body[src])[:128] if body.get(src) is not None else None)
                for key, src in (("session_status", "status"), ("vm_id", "vm_id"),
                                 ("vm_state", "vm_state"))}

        if wake_vm and meta["vm_id"] and meta["vm_state"] != "DISABLED":
            try:
                w = await client.post(
                    VM_WAKE_API,
                    headers={"Cookie": cookie_header(jar)},
                    json={"vm_id": meta["vm_id"], "retry_count": 0,
                          "connect_attempt_id": str(uuid.uuid4())},
                )
                meta["vm_wake_http"] = str(w.status_code)
            except httpx.HTTPError as exc:
                meta["vm_wake_http"] = type(exc).__name__
            # The wake's own answer says little: muse.ai answers 403 to a wake for a
            # VM that is already RUNNING. Judge by the state the session reports.
            meta["vm_state_after"] = await _confirm_running(
                client, jar, expires, timeout=timeout,
                confirm_s=wake_confirm_seconds() if confirm_s is None else confirm_s,
                poll_s=poll_s, sleep=sleep, clock=clock)
            # None when no poll answered, or muse.ai itself reports UNKNOWN (it does so
            # for VMs that serve requests fine): not evidence the VM is down.
            meta["vm_wake_ok"] = (None if meta["vm_state_after"] in (None, "UNKNOWN")
                                  else meta["vm_state_after"] == "RUNNING")

    return SessionInfo(ok=meta["session_status"] == "assigned", cookies=jar,
                       cookie_expires=expires, meta=meta)


async def _confirm_running(
    client: httpx.AsyncClient, jar: dict[str, str], expires: dict[str, int], *,
    timeout: float, confirm_s: float, poll_s: float,
    sleep: Callable[[float], Awaitable[object]], clock: Callable[[], float],
) -> str | None:
    """Poll the session endpoint until the VM is ``RUNNING`` or ``confirm_s`` passes.
    Returns the last ``vm_state`` seen. Errors only cost that poll."""
    deadline = clock() + confirm_s
    state: str | None = None
    while True:
        remaining = deadline - clock()
        try:
            resp = await client.get(SESSION_API, headers={"Cookie": cookie_header(jar)},
                                    timeout=max(1.0, min(timeout, remaining)))
        except httpx.HTTPError:
            resp = None
        if resp is not None and resp.status_code < 400:
            _merge_cookies(resp, jar, expires)
            if (seen := _json_body(resp).get("vm_state")) is not None:
                state = str(seen)[:128]
                if state == "RUNNING":
                    return state
        if clock() + poll_s > deadline:
            return state
        await sleep(poll_s)
