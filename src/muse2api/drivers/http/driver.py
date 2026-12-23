"""HTTP/WebSocket protocol driver: talks to muse.ai's gateway directly, no browser.

Each account keeps one Noise-encrypted WebSocket to its cloud VM
(``gateway.GatewayClient``); requests are multiplexed over it as tunnelled HTTP
streams. Every request opens a fresh conversation (stateless, like the browser
driver's default): attachments go inline (or are uploaded to the workspace
when large), the turn is sent with ``/chat/stream``, progress arrives on
``/chat/subscribe`` and ``/chat/history`` is the source of truth for the
answer and its files, which are downloaded over the same tunnel.

Protocol facts were ported from muse4ai (MIT) and re-verified live 2026-11-28.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import re
import secrets
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from ...accounts.model import Account
from ...config import Settings
from ...errors import (
    UpstreamAuthError,
    UpstreamError,
    UpstreamQuotaError,
    UpstreamRefused,
    UpstreamRegionBlocked,
    UpstreamTimeout,
    UpstreamVideoLimit,
)
from ...upstream import muse
from ..base import (
    ChatRequest,
    DriverCapabilities,
    ImageRequest,
    InputImage,
    MediaResult,
    MuseDriver,
    SessionInfo,
    VideoRequest,
)
from .events import TERMINAL, GwFile, GwTurn, classify, last_turn, wanted
from .gateway import GatewayClient, GatewayError

log = logging.getLogger(__name__)

INLINE_MAX_BYTES = 2 * 1024 * 1024
"""Bigger attachments go through the workspace upload (a ~4 MiB request closes the socket)."""
UPLOAD_CHUNK = 512 * 1024
UPLOAD_DIR = "workspace/user/files/"
HISTORY_POLL_S = 3.0
STABLE_GAP_S = 3.0
SETTLE_S = {"image": STABLE_GAP_S * 2, "video": 20.0}
"""How long files must stay the same before a still-running reply is taken as delivered. Longer
for video: the sentence saying it is only a draft can follow the file."""
MEDIA_GRACE_S = {"image": 8.0, "video": 90.0}
OVERRUN_FACTOR = 2.5
# "Creating your 30 second video": Muse closes the turn and delivers the file minutes later.
_STILL_MAKING = re.compile(
    r"\bđang (?:được )?(?:tạo|dựng|render|xử lý)|\b(?:generating|creating|rendering|making|working on)\b", re.I)
_GAVE_UP = re.compile(
    r"\b(?:can't|can’t|cannot|couldn't|couldn’t|unable|failed|not available|unavailable)\b"
    r"|không thể|chưa tạo được|không tạo được|không khả dụng|thất bại", re.I)
"""Soft timeout while Muse still reports the task running (same as the browser driver)."""

_EXT = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "image/gif": "gif"}


def _raise_signal(status: int | None, text: str, default: type[UpstreamError] = UpstreamError):
    kind = classify(status, text)
    msg = text[:300] or f"HTTP {status}"
    if kind == "quota":
        raise UpstreamQuotaError(msg)
    if kind in ("auth", "anomaly"):
        raise UpstreamAuthError(msg)
    raise default(msg)


class _Conn:
    def __init__(self, client: GatewayClient) -> None:
        self.client = client
        self.lock = asyncio.Lock()


class HttpDriver(MuseDriver):
    name = "http"
    capabilities = DriverCapabilities(chat=True, chat_images=True, image=True, image_edit=True,
                                      video=True, renew_session=True)

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._conns: dict[str, _Conn] = {}
        self._warming: set[asyncio.Task] = set()

    # ------------------------------------------------------------ lifecycle
    async def shutdown(self) -> None:
        for t in list(self._warming):
            t.cancel()
        for c in list(self._conns.values()):
            with contextlib.suppress(Exception):
                await c.client.close()
        self._conns.clear()

    async def health(self) -> dict[str, Any]:
        return {"driver": self.name, "ok": True,
                "connections": {aid: c.client.is_open() for aid, c in self._conns.items()}}

    def prewarm(self, account: Account) -> None:
        task = asyncio.create_task(self._quiet_connect(account))
        self._warming.add(task)
        task.add_done_callback(self._warming.discard)

    async def _quiet_connect(self, account: Account) -> None:
        with contextlib.suppress(Exception):
            await self._client(account)

    async def _client(self, account: Account) -> GatewayClient:
        conn = self._conns.get(account.id)
        if conn is None:
            conn = self._conns[account.id] = _Conn(GatewayClient(
                account.cookies, proxy=self.settings.browser_proxy or None))
        async with conn.lock:
            if conn.client.is_open():
                return conn.client
            # Cookies renewed by keepalive since the last connect win over older ones.
            conn.client.cookies.update(account.cookies)
            try:
                await conn.client.connect()
            except GatewayError as exc:
                if exc.step == "session" and exc.status in (401, 403):
                    raise UpstreamAuthError(str(exc)) from exc
                if exc.step == "token" and exc.status in (401, 403):
                    raise UpstreamAuthError(str(exc)) from exc
                raise UpstreamError(f"gateway connect failed ({exc.step}): {exc}") from exc
            log.info("gateway open for %s (woke=%s)", account.id, conn.client.last_woke)
            return conn.client

    async def _history_turn(self, account: Account, sid: str) -> GwTurn | None:
        """One history read; a dropped socket is reopened once. None = not readable now."""
        for attempt in (0, 1):
            try:
                client = await self._client(account)
                status, data = await client.history(sid)
            except (GatewayError, UpstreamError):
                if attempt:
                    return None
                continue
            if status == 200:
                return last_turn(data)
            if status is None and not attempt:
                continue
            return None
        return None

    # ------------------------------------------------------------ sending
    async def _upload(self, client: GatewayClient, data: bytes, filename: str) -> str:
        dot = filename.rfind(".")
        ext = filename[dot:] if dot > 0 else ""
        final = f"{UPLOAD_DIR}ref_{secrets.token_hex(4)}{ext}"
        part = f"{UPLOAD_DIR}.upload-{uuid.uuid4()}.part"
        try:
            for i in range(0, max(1, len(data)), UPLOAD_CHUNK):
                piece = data[i:i + UPLOAD_CHUNK]
                st, r = await client.fs("write", {
                    "path": part, "data_base64": base64.b64encode(piece).decode(),
                    "overwrite": i == 0, "append": i != 0, "create_parent": i == 0})
                if st != 200 or not (isinstance(r, dict) and r.get("ok")):
                    raise UpstreamError(f"workspace upload refused (HTTP {st})")
            st, r = await client.fs("stat", {"path": part})
            size = (r or {}).get("result", {}).get("size") if isinstance(r, dict) else None
            if size != len(data):
                raise UpstreamError(f"workspace upload size mismatch ({size}/{len(data)})")
            st, r = await client.fs("rename", {"source": part, "destination": final,
                                               "create_parent": True, "overwrite": True})
            if st != 200 or not (isinstance(r, dict) and r.get("ok")):
                raise UpstreamError(f"workspace rename refused (HTTP {st})")
            return final
        except BaseException:
            with contextlib.suppress(Exception):
                await client.fs("delete", {"path": part, "recursive": False})
            raise

    async def _items(self, client: GatewayClient, text: str,
                     images: list[InputImage]) -> list[dict]:
        items: list[dict] = []
        for n, img in enumerate(images, 1):
            filename = f"ref-{n}.{_EXT.get(img.mime, 'png')}"
            if len(img.data) <= INLINE_MAX_BYTES:
                items.append({"type": "image", "mime_type": img.mime, "filename": filename,
                              "data_base64": base64.b64encode(img.data).decode()})
            else:
                path = await self._upload(client, img.data, filename)
                items.append({"type": "file_ref", "mime_type": img.mime, "path": path,
                              "filename": filename})
        items.append({"type": "text", "text": text})
        return items

    async def _send(self, account: Account, text: str, images: list[InputImage]) -> str:
        """Sends one turn into a new conversation and returns its session id."""
        client = await self._client(account)
        items = await self._items(client, text, images)
        sid = str(uuid.uuid4())
        try:
            st = await client.send_chat(sid, items)
        except GatewayError:
            client = await self._client(account)  # socket dropped: reopen once
            st = await client.send_chat(sid, items)
        await client.wait(st, 60)
        client.forget(st)
        ack = st.last or {}
        err = ack.get("error")
        if st.status is not None and st.status != 200 or err or ack.get("ok") is False:
            msg = err.get("message") if isinstance(err, dict) else str(err or "")
            code = err.get("code") if isinstance(err, dict) else ""
            _raise_signal(st.status, f"{code or ''} {msg or ''}".strip()
                          or f"Muse refused the turn (HTTP {st.status})")
        if not st.done:
            log.warning("no ack for %s within 60s; following the conversation anyway", sid)
        return str(ack.get("session_id") or sid)

    async def _subscribe(self, account: Account, sid: str):
        with contextlib.suppress(Exception):
            return await (await self._client(account)).subscribe(sid)
        return None

    # ------------------------------------------------------------ chat
    async def chat_stream(self, account: Account, req: ChatRequest) -> AsyncIterator[str]:
        sid = await self._send(account, req.prompt, req.images)
        client = await self._client(account)
        sub = await self._subscribe(account, sid)
        started = time.monotonic()
        emitted = ""
        kinds: dict[str, str] = {}
        last_msg: str | None = None
        seen = 0
        task_status: str | None = None
        try:
            while True:
                if req.cancel and req.cancel.is_set():
                    return
                elapsed = time.monotonic() - started
                if elapsed > req.timeout:
                    raise UpstreamTimeout("assistant reply timed out")
                if not emitted and elapsed > req.first_token_timeout:
                    raise UpstreamTimeout("no first token from assistant")
                if sub is None or sub.done:
                    break  # live stream gone: finish from history below
                if not sub.records[seen:]:
                    await client.wait_change(sub, 1.0)
                for rec in sub.records[seen:]:
                    seen += 1
                    ev = rec.get("event") or ""
                    p = rec.get("payload") if isinstance(rec.get("payload"), dict) else {}
                    if p.get("session_id") not in (None, sid):
                        continue
                    if ev == "delta.message_start":
                        meta = p.get("metadata") if isinstance(p.get("metadata"), dict) else {}
                        kinds[str(p.get("message_id"))] = str(meta.get("message_kind") or "")
                    elif ev == "delta.text_append" and isinstance(p.get("text"), str):
                        mid = str(p.get("message_id"))
                        if kinds.get(mid) == "commentary":
                            continue
                        piece = p["text"]
                        if emitted and last_msg is not None and mid != last_msg:
                            piece = "\n\n" + piece
                        last_msg = mid
                        if piece:
                            emitted += piece
                            yield piece
                    elif ev == "task.status" and isinstance(p.get("status"), str):
                        task_status = p["status"]
                    elif ev == "error" or rec.get("ok") is False:
                        e = rec.get("error") if isinstance(rec.get("error"), dict) else {}
                        if e.get("code") != "not_found":
                            _raise_signal(None, f"{e.get('code') or ''} {e.get('message') or ''}")
                if task_status in ("completed", "failed", "cancelled", "canceled", "error"):
                    break
            # Reconcile with history: the stored answer is authoritative.
            while True:
                turn = await self._history_turn(account, sid)
                if turn and (turn.looks_done() or task_status in TERMINAL) and turn.text:
                    if turn.text.startswith(emitted):
                        rest = turn.text[len(emitted):]
                        if rest:
                            yield rest
                    else:
                        # The live stream carries no message kind, so a commentary preamble
                        # ("I'll compute…") may have been streamed; history is not re-sent.
                        log.info("streamed text of %s differs from the stored answer "
                                 "(%d vs %d chars)", sid, len(emitted), len(turn.text))
                    if turn.status == "failed" and not turn.text:
                        raise UpstreamError("Muse reported the task failed")
                    return
                if turn and turn.status == "failed":
                    raise UpstreamError("Muse reported the task failed")
                if req.cancel and req.cancel.is_set():
                    return
                if time.monotonic() - started > req.timeout:
                    if emitted:
                        return
                    raise UpstreamTimeout("assistant reply timed out")
                if turn and turn.text and turn.text.startswith(emitted) and turn.text != emitted:
                    rest = turn.text[len(emitted):]
                    emitted = turn.text
                    yield rest
                await asyncio.sleep(1.0)
        finally:
            if sub is not None:
                client.forget(sub)

    # ------------------------------------------------------------ media
    @staticmethod
    def _media_prompt(prompt: str, kind: str, size: str | None, duration: int | None = None) -> str:
        hints = []
        if size:
            hints.append(f"aspect ratio {size}")
        if duration:
            hints.append(f"{duration} seconds long")
        verb = "Generate an image" if kind == "image" else "Generate a video"
        suffix = f" ({', '.join(hints)})" if hints else ""
        return f"{verb}{suffix}: {prompt}"

    @staticmethod
    def _check_region(kind: str, turn: GwTurn, *, has_media: bool, waited: float) -> bool:
        """Raise when Muse refused the video by country. False: it is still retrying."""
        if kind != "video":
            return True
        refusal = muse.region_refusal([*turn.commentary.split("\n\n"), turn.answer],
                                      has_media=has_media)
        if refusal:
            if muse.is_retrying(refusal) and waited < MEDIA_GRACE_S["video"]:
                return False
            raise UpstreamRegionBlocked(refusal[:300])
        return True

    async def _follow_media(self, account: Account, sid: str, kind: str, timeout: float,
                            on_progress, cancel: asyncio.Event | None) -> list[GwFile]:
        client = await self._client(account)
        sub = await self._subscribe(account, sid)
        started = time.monotonic()
        files_sig: tuple | None = None
        files_since = 0.0
        no_media_since: float | None = None
        try:
            while True:
                if cancel and cancel.is_set():
                    raise asyncio.CancelledError
                if sub is not None and not sub.done:
                    n = len(sub.records)
                    await client.wait_change(sub, HISTORY_POLL_S)
                    if len(sub.records) > n:
                        await asyncio.sleep(0.3)  # let a burst of events land
                else:
                    await asyncio.sleep(HISTORY_POLL_S)
                elapsed = time.monotonic() - started
                if on_progress:
                    with contextlib.suppress(Exception):
                        on_progress(min(95, int(elapsed / max(timeout, 1) * 100)))
                turn = await self._history_turn(account, sid)
                running = bool(turn and turn.status in ("running", "in_progress", "queued",
                                                        "pending", "started", "working"))
                if turn is not None:
                    got = wanted(kind, turn.files)
                    done = turn.looks_done()
                    if got:
                        sig = tuple(f.path for f in got)
                        if sig != files_sig:
                            files_sig, files_since = sig, time.monotonic()
                        if done or time.monotonic() - files_since >= SETTLE_S.get(kind, 6.0):
                            if self._check_region(kind, turn, has_media=True,
                                                  waited=time.monotonic() - files_since):
                                return got
                    elif done:
                        if kind == "video" and (limit := muse.video_limit(
                                [*turn.commentary.split("\n\n"), turn.answer])):
                            raise UpstreamVideoLimit(limit[:300])
                        if turn.status == "failed":
                            _raise_signal(None, turn.text or "Muse reported the task failed")
                        no_media_since = no_media_since or time.monotonic()
                        if not self._check_region(kind, turn, has_media=False,
                                                  waited=time.monotonic() - no_media_since):
                            continue
                        text = turn.text
                        background = (kind == "video" and _STILL_MAKING.search(text)
                                      and not _GAVE_UP.search(text))
                        if (not background and
                                time.monotonic() - no_media_since >= MEDIA_GRACE_S.get(kind, 8.0)):
                            if classify(None, text):
                                _raise_signal(None, text)
                            raise UpstreamRefused(
                                f"muse.ai answered without a {kind}: {text[:300]}")
                    else:
                        no_media_since = None
                if elapsed >= timeout and not (running and elapsed < timeout * OVERRUN_FACTOR):
                    raise UpstreamTimeout(f"{kind} generation timed out after {int(elapsed)}s")
        finally:
            if sub is not None:
                client.forget(sub)

    async def _download(self, account: Account, f: GwFile, kind: str) -> MediaResult:
        last: Exception | None = None
        for _ in range(3):
            try:
                client = await self._client(account)
                status, ctype, data = await client.fetch_file(f.path)
            except (GatewayError, UpstreamError) as exc:
                last = exc
                continue
            if status == 200 and data and (f.byte_len is None or len(data) == f.byte_len):
                mime = (ctype or f.mime or ("video/mp4" if kind == "video" else "image/png"))
                return MediaResult(data=data, mime=mime.split(";")[0].strip(), kind=kind,
                                   width=f.width, height=f.height)
            last = UpstreamError(f"download of {f.path} gave HTTP {status}, {len(data)} bytes")
        raise UpstreamError(f"failed to download generated {kind}: {last}")

    async def _generate(self, account: Account, prompt: str, images: list[InputImage],
                        kind: str, timeout: float, on_progress, cancel) -> list[MediaResult]:
        sid = await self._send(account, prompt, images)
        files = await self._follow_media(account, sid, kind, timeout, on_progress, cancel)
        out = [await self._download(account, f, kind) for f in files]
        if on_progress:
            with contextlib.suppress(Exception):
                on_progress(100)
        return out

    async def generate_image(self, account: Account, req: ImageRequest) -> list[MediaResult]:
        prompt = self._media_prompt(req.prompt, "image", req.size)
        results: list[MediaResult] = []
        while len(results) < max(1, req.n):
            got = await self._generate(account, prompt, req.reference_images, "image",
                                       req.timeout, req.on_progress, req.cancel)
            for r in got[:max(1, req.n) - len(results)]:
                r.revised_prompt = req.prompt
                results.append(r)
        return results

    async def generate_video(self, account: Account, req: VideoRequest) -> MediaResult:
        prompt = self._media_prompt(req.prompt, "video", req.size, req.duration)
        images = ([req.first_frame] if req.first_frame else []) + req.reference_images
        got = await self._generate(account, prompt, images, "video", req.timeout,
                                   req.on_progress, req.cancel)
        return got[-1]

    # ------------------------------------------------------------ session
    async def renew_session(self, account: Account) -> SessionInfo:
        info = await muse.renew_session(account.cookies, proxy=self.settings.browser_proxy or None)
        conn = self._conns.get(account.id)
        if conn is not None:
            conn.client.cookies.update(info.cookies)
        return info
