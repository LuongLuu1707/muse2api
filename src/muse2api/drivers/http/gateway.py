"""Client for muse.ai's "hatch" gateway: HTTP requests tunnelled over one
Noise-encrypted WebSocket to the account's cloud VM.

Ported from muse4ai (MIT, desktop/src/shared/gateway/client.ts). muse4ai runs
this inside a hidden muse.ai page; here it runs in plain Python: the session
REST calls carry the account's cookies, the socket authenticates with the
short-lived token those calls return.

Connect sequence: GET /api/session (wake the VM if it sleeps) -> POST
/api/hatch/token -> POST /api/hatch/noise-notary-token -> WebSocket
wss://hatch.metaaivm.com/v1/noise -> Noise XX handshake. After that every
request is a protobuf frame carrying method/path/headers/body, and every reply
streams back as head/body/reset frames for its stream id.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import secrets
import time
import uuid
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlencode, urlparse

import httpx
import websockets

from ...upstream.muse import SITE, USER_AGENT, cookie_header
from .noise import HandshakeError, Transport, initiator_handshake
from .proto import (
    ProtoError,
    decode_fields,
    field_bytes,
    field_string,
    field_varint,
    get_bytes,
    get_str,
    num,
)

APP_ID = "hatch-web"
GATEWAY_URL = "wss://hatch.metaaivm.com/v1/noise"
NODE_ID = "muse2api"
MAX_FRAME_PAYLOAD = 65_489
CHAT_CAPABILITIES = ["chat_cancel", "delta_stream", "custom_reactions",
                     "custom_reactions_facebook_thumbs_up_v1"]
VM_WAKE_WAIT_S = 90.0


class GatewayError(Exception):
    """``reason``: connect_failed | stream_lost | protocol_mismatch | fetch_failed."""

    def __init__(self, message: str, reason: str, step: str | None = None,
                 status: int | None = None) -> None:
        super().__init__(message)
        self.reason = reason
        self.step = step
        self.status = status


def vm_running(state: Any) -> bool:
    """A missing or UNKNOWN state is tried as running (a socket failure then wakes the VM)."""
    return not isinstance(state, str) or state.lower() in ("", "unknown", "running", "live", "ready")


@dataclass
class Stream:
    id: int
    kind: str  # plain | ndjson
    limit: int
    status: int | None = None
    headers: list[tuple[str, str]] = field(default_factory=list)
    body: list[bytes] = field(default_factory=list)
    size: int = 0
    done: bool = False
    reset: tuple[int, str] | None = None
    buf: str = ""
    records: list[dict] = field(default_factory=list)
    last: dict | None = None
    changed: asyncio.Event = field(default_factory=asyncio.Event)

    def header(self, name: str) -> str | None:
        name = name.lower()
        return next((v for k, v in self.headers if k.lower() == name), None)

    def finish(self, reset: tuple[int, str] | None = None) -> None:
        if not self.done:
            self.done = True
            if reset and not self.reset:
                self.reset = reset
        self.changed.set()


class GatewayClient:
    def __init__(self, cookies: dict[str, str], *, proxy: str | None = None) -> None:
        self.cookies = dict(cookies)
        self.cookie_expires: dict[str, int] = {}
        self.proxy = proxy or None
        self._ws: Any = None
        self._tx: Transport | None = None
        self._reader: asyncio.Task | None = None
        self._send_lock = asyncio.Lock()
        self._next_stream = 1
        self._streams: dict[int, Stream] = {}
        self._assembling: dict[int, dict[int, bytes]] = {}
        self.opened_at: float | None = None
        self.closed_code: int | None = None
        self.last_woke = False
        self.vm_state: str | None = None

    # ------------------------------------------------------------ connect
    def is_open(self) -> bool:
        return self._ws is not None and self._tx is not None and self._reader is not None \
            and not self._reader.done()

    def _http(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=30.0, proxy=self.proxy,
            headers={"User-Agent": USER_AGENT, "Origin": SITE, "Referer": f"{SITE}/",
                     "Accept": "*/*", "Accept-Language": "en-US,en;q=0.9", "x-app-id": APP_ID,
                     # /api/hatch/token answers 403 without the fetch metadata a page sends.
                     "Sec-Fetch-Dest": "empty", "Sec-Fetch-Mode": "cors",
                     "Sec-Fetch-Site": "same-origin"})

    def _merge(self, resp: httpx.Response) -> None:
        for c in resp.cookies.jar:
            if c.value:
                self.cookies[c.name] = c.value
            if c.expires:
                self.cookie_expires[c.name] = int(c.expires)

    async def _rest(self, client: httpx.AsyncClient, method: str, path: str,
                    body: Any = None) -> tuple[int, dict]:
        try:
            resp = await client.request(method, SITE + path, json=body,
                                        headers={"Cookie": cookie_header(self.cookies)})
        except httpx.HTTPError:
            return 0, {}
        self._merge(resp)
        try:
            data = resp.json()
        except ValueError:
            data = {}
        return resp.status_code, data if isinstance(data, dict) else {}

    async def _wake(self, client: httpx.AsyncClient, vm: str) -> dict:
        t0 = time.monotonic()
        retry = 0
        last_wake = -1e9
        info: dict = {}
        while time.monotonic() - t0 < VM_WAKE_WAIT_S:
            if time.monotonic() - last_wake >= 10:
                last_wake = time.monotonic()
                await self._rest(client, "POST", "/api/hatch/vm/wake",
                                 {"vm_id": vm, "retry_count": retry,
                                  "connect_attempt_id": str(uuid.uuid4())})
                retry += 1
            await asyncio.sleep(2)
            _, info = await self._rest(client, "GET", "/api/session?vm_state=live")
            if vm_running(info.get("vm_state")):
                return info
        raise GatewayError("the account's Muse machine did not wake up", "connect_failed", "wake")

    async def connect(self) -> None:
        try:
            await self._connect_once(False)
        except GatewayError as exc:
            if exc.step != "socket":
                raise
            await self._connect_once(True)

    async def _connect_once(self, force_wake: bool) -> None:
        await self.close()
        async with self._http() as client:
            status, info = await self._rest(client, "GET", "/api/session?vm_state=live")
            if status in (401, 403):
                raise GatewayError(f"session rejected (HTTP {status})", "connect_failed",
                                   "session", status)
            endpoint = str(info.get("endpoint_url") or info.get("endpointUrl") or "")
            if not endpoint:
                raise GatewayError("Muse assigned no machine to this session", "connect_failed",
                                   "session", status)
            vm = str(info.get("vm_id") or info.get("vmId") or "")
            host = urlparse(endpoint).hostname or ""
            if not vm and host.endswith(".metaaivm.com"):
                vm = host.split(".")[0]
            woke = False
            if force_wake or not vm_running(info.get("vm_state")):
                if not vm:
                    raise GatewayError("Muse assigned no machine to this session",
                                       "connect_failed", "session", status)
                info = {**info, **(await self._wake(client, vm))}
                woke = True
            st, tok = await self._rest(client, "POST", "/api/hatch/token",
                                       {"vmAddress": endpoint, "vmName": vm})
            token = tok.get("token")
            if not isinstance(token, str) or not token:
                raise GatewayError("could not get a Muse gateway token", "connect_failed",
                                   "token", st)
            notary = tok.get("notary_token") if isinstance(tok.get("notary_token"), str) else ""
            st, nt = await self._rest(client, "POST", "/api/hatch/noise-notary-token",
                                      {"vmName": vm})
            if isinstance(nt.get("notaryToken"), str) and nt["notaryToken"]:
                notary = nt["notaryToken"].strip()
        q = {"vm_id": vm, "auth_token": token}
        if notary:
            q["notary_token"] = notary
        q["app_id"] = APP_ID
        q["request_id"] = str(uuid.uuid4())
        url = f"{GATEWAY_URL}?{urlencode(q)}"
        try:
            kwargs: dict[str, Any] = {"additional_headers": {"Origin": SITE},
                                      "user_agent_header": USER_AGENT,
                                      "max_size": None, "open_timeout": 30,
                                      "ping_interval": 20, "ping_timeout": 20}
            if self.proxy:
                kwargs["proxy"] = self.proxy
            ws = await websockets.connect(url, **kwargs)
        except Exception as exc:
            raise GatewayError(f"could not open the Muse gateway socket: {exc!r}"[:200],
                               "connect_failed", "socket") from exc
        self._ws = ws

        def is_challenge(p2: bytes) -> bool:
            try:
                f = decode_fields(p2)
                c = get_bytes(f, 3)
                return bool(f.get(1)) and num(f, 2) in (1, 2) and c is not None and len(c) == 32
            except ProtoError:
                return False

        async def exchange(m1: bytes) -> bytes:
            await ws.send(m1)
            m = await asyncio.wait_for(ws.recv(), 30)
            return m if isinstance(m, bytes) else m.encode()

        try:
            self._tx = await initiator_handshake(exchange, ws.send,
                                                 field_bytes(1, secrets.token_bytes(32)),
                                                 is_challenge)
        except (HandshakeError, asyncio.TimeoutError, websockets.WebSocketException) as exc:
            await self.close()
            if isinstance(exc, HandshakeError) and exc.step == "challenge":
                raise GatewayError("Muse asked for an extra verification", "connect_failed",
                                   "challenge") from exc
            raise GatewayError(f"Noise handshake failed: {exc!r}"[:200], "connect_failed",
                               "handshake") from exc
        self._reader = asyncio.create_task(self._read_loop(ws))
        self.opened_at = time.time()
        self.closed_code = None
        self.last_woke = woke
        self.vm_state = info.get("vm_state") if isinstance(info.get("vm_state"), str) else None

    async def close(self) -> None:
        ws, reader = self._ws, self._reader
        self._ws = self._tx = self._reader = None
        if reader and not reader.done():
            reader.cancel()
            with contextlib.suppress(BaseException):
                await reader
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close()
        self._fail_all("closed")

    def _fail_all(self, reason: str) -> None:
        for st in self._streams.values():
            st.finish((-1, reason))

    # ------------------------------------------------------------ frames
    async def _read_loop(self, ws: Any) -> None:
        try:
            async for raw in ws:
                if isinstance(raw, str):
                    raw = raw.encode()
                try:
                    self._on_transport(raw)
                except (ProtoError, ValueError) as exc:
                    if os.environ.get("MUSE2API_GW_DEBUG"):
                        print("gateway frame error:", repr(exc)[:200])
        except websockets.ConnectionClosed as exc:
            self.closed_code = exc.rcvd.code if exc.rcvd else None
        finally:
            self._fail_all("stream closed")

    def _on_transport(self, raw: bytes) -> None:
        if not self._tx:
            return
        pt = self._tx.recv.decrypt(b"", raw)
        f = decode_fields(pt)
        cid = num(f, 1)
        idx = num(f, 2)
        total = num(f, 3, 1) or 1
        payload = get_bytes(f, 4) or b""
        whole = payload
        if total != 1:
            if total > 100_000 or idx >= total:
                raise ProtoError("bad chunk index")
            parts = self._assembling.setdefault(cid, {})
            parts[idx] = payload
            if len(parts) < total:
                return
            del self._assembling[cid]
            whole = b"".join(parts.get(i, b"") for i in range(total))
        inner = get_bytes(decode_fields(whole), 1)
        if inner is None:
            raise ProtoError("missing frame")
        frame = decode_fields(inner)
        st = self._streams.get(num(frame, 1))
        if st is None:
            return
        data: bytes | None = None
        end = False
        head, body, rst = get_bytes(frame, 3), get_bytes(frame, 4), get_bytes(frame, 5)
        if head is not None:
            r = decode_fields(head)
            st.status = num(r, 1)
            st.headers = []
            for h in r.get(2, []):
                if isinstance(h, bytes):
                    hf = decode_fields(h)
                    st.headers.append((get_str(hf, 1), get_str(hf, 2)))
            data = get_bytes(r, 3)
            end = num(r, 4) == 1
        elif body is not None:
            b = decode_fields(body)
            data = get_bytes(b, 1)
            end = num(b, 2) == 1
        elif rst is not None:
            r = decode_fields(rst)
            st.finish((num(r, 1), get_str(r, 2)[:200]))
            return
        if data:
            if st.kind == "ndjson":
                st.buf += data.decode(errors="replace")
                while (i := st.buf.find("\n")) >= 0:
                    line, st.buf = st.buf[:i], st.buf[i + 1:]
                    if line.strip():
                        self._push(st, line, False)
            else:
                st.size += len(data)
                if st.size > st.limit:
                    st.finish((-2, "too large"))
                    return
                st.body.append(data)
        if end:
            if st.kind == "ndjson" and st.buf.strip():
                self._push(st, st.buf, True)
            st.buf = ""
            st.finish()
        st.changed.set()

    @staticmethod
    def _push(st: Stream, line: str, final: bool) -> None:
        try:
            v = json.loads(line)
            rec = v if isinstance(v, dict) else {"raw": line[:300]}
        except ValueError:
            rec = {"raw": line[:300]}
        st.records.append(rec)
        st.last = rec

    async def _enqueue(self, plain: bytes) -> None:
        async with self._send_lock:
            if not self.is_open():
                raise GatewayError("gateway connection closed", "stream_lost")
            cid = secrets.randbits(63)
            total = max(1, -(-len(plain) // MAX_FRAME_PAYLOAD))
            for i in range(total):
                part = plain[i * MAX_FRAME_PAYLOAD:(i + 1) * MAX_FRAME_PAYLOAD]
                fr = field_varint(1, cid) + field_varint(2, i) + field_varint(3, total) \
                    + field_bytes(4, part)
                await self._ws.send(self._tx.send.encrypt(b"", fr))

    # ------------------------------------------------------------ requests
    async def request(self, method: str, path: str, body: Any = None, kind: str = "plain",
                      limit: int = 64 * 1024 * 1024) -> Stream:
        if not self.is_open():
            raise GatewayError("gateway connection closed", "stream_lost")
        sid = self._next_stream
        self._next_stream += 1
        hdrs = [("x-app-id", APP_ID), ("accept-encoding", "identity")]
        b = b"" if body is None else json.dumps(body, separators=(",", ":")).encode()
        if b:
            hdrs.append(("content-type", "application/json"))
        app = field_string(1, method) + field_string(2, path)
        for k, v in hdrs:
            app += field_bytes(3, field_string(1, k) + field_string(2, v))
        if b:
            app += field_bytes(4, b)
        app += field_varint(5, 1)
        st = Stream(id=sid, kind=kind, limit=limit)
        self._streams[sid] = st
        await self._enqueue(field_varint(1, 0) + field_bytes(2, field_varint(1, sid)
                                                             + field_bytes(2, app)))
        return st

    async def wait(self, st: Stream, timeout: float, need_done: bool = True) -> bool:
        """True once the stream is done (or has a status when ``need_done`` is False)."""
        deadline = time.monotonic() + timeout
        while True:
            if st.done or (not need_done and st.status is not None):
                return True
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            st.changed.clear()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(st.changed.wait(), left)

    async def wait_change(self, st: Stream, timeout: float) -> None:
        """Returns as soon as anything arrives on the stream (or it ends), at most ``timeout``."""
        if st.done:
            return
        st.changed.clear()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(st.changed.wait(), timeout)

    def forget(self, st: Stream) -> None:
        self._streams.pop(st.id, None)

    async def json(self, method: str, path: str, body: Any = None,
                   timeout: float = 30.0) -> tuple[int | None, Any]:
        st = await self.request(method, path, body)
        try:
            if not await self.wait(st, timeout):
                return None, None
            txt = b"".join(st.body).decode(errors="replace")
            try:
                data = json.loads(txt) if txt else None
            except ValueError:
                data = {"raw": txt[:300]}
            return st.status, data
        finally:
            self.forget(st)

    async def send_chat(self, session_id: str, items: list[dict]) -> Stream:
        return await self.request("POST", "/chat/stream", {
            "items": items, "node_id": NODE_ID, "capabilities": CHAT_CAPABILITIES,
            "session_id": session_id, "timezone": "UTC"}, "ndjson")

    async def subscribe(self, session_id: str, after_stream_seq: int = 0) -> Stream:
        return await self.request("POST", "/chat/subscribe", {
            "after_stream_seq": after_stream_seq, "after_chat_event_seq": 0,
            "capabilities": CHAT_CAPABILITIES, "session_id": session_id}, "ndjson")

    async def history(self, session_id: str, limit: int = 200) -> tuple[int | None, Any]:
        from urllib.parse import quote
        return await self.json("GET", f"/chat/history?session_id={quote(session_id)}"
                                      f"&limit={max(1, min(500, limit))}")

    async def sessions(self, limit: int = 50) -> tuple[int | None, Any]:
        return await self.json("GET", f"/api/session/list?limit={max(1, min(200, limit))}")

    async def fetch_file(self, path: str, timeout: float = 300.0,
                         limit: int = 512 * 1024 * 1024) -> tuple[int | None, str | None, bytes]:
        """GET /fs/raw<workspace path>. Returns (status, content-type, bytes)."""
        st = await self.request("GET", f"/fs/raw{path}", None, "plain", limit)
        try:
            ok = await self.wait(st, timeout)
            if not ok or (st.reset and st.reset[0] != 0):
                raise GatewayError(f"download of {path} failed: "
                                   f"{st.reset or 'timeout'}", "fetch_failed",
                                   status=st.status)
            return st.status, st.header("content-type"), b"".join(st.body)
        finally:
            self.forget(st)

    async def fs(self, op: str, body: dict, timeout: float = 120.0) -> tuple[int | None, Any]:
        return await self.json("POST", f"/fs/{op}", body, timeout)
