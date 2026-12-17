"""Normalised views of muse.ai gateway data (history, files, errors).

Field names follow what the gateway sent live in 2026-11; the done/file rules
are ported from muse4ai (MIT, desktop/src/shared/gateway/events.ts).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

RUNNING = {"running", "in_progress", "queued", "pending", "started", "working"}
TERMINAL = {"completed", "failed", "cancelled", "canceled", "error"}


@dataclass
class GwFile:
    path: str
    mime: str | None = None
    byte_len: int | None = None
    width: int | None = None
    height: int | None = None


@dataclass
class GwTurn:
    user_text: str = ""
    answer: str = ""
    answer_ready: bool = False
    answer_final: bool = False
    commentary: str = ""
    status: str | None = None
    files: list[GwFile] = field(default_factory=list)

    @property
    def text(self) -> str:
        return self.answer or self.commentary

    def looks_done(self) -> bool:
        if self.status in RUNNING:
            return False
        if self.status in TERMINAL:
            return True
        return self.answer_ready and self.answer_final


def workspace_path(p: str) -> str:
    """``sandbox://workspace/x`` / ``.../media/raw/workspace/x`` -> ``/workspace/x``."""
    x = str(p or "").split("sandbox://")[-1]
    m = re.search(r"/(?:media|fs)/raw/(.+)$", x)
    if m:
        x = m.group(1)
    x = x.split("?")[0]
    return x if x.startswith("/") else "/" + x


def _int(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _file_of(v: dict) -> GwFile | None:
    p = v.get("path")
    if not isinstance(p, str) or not p:
        return None
    if not ("/workspace" in p or p.startswith("sandbox://") or "/raw/" in p
            or p.startswith("workspace/")):
        return None
    if v.get("missing") is True:
        return None
    mime = v.get("mime") or v.get("mime_type")
    return GwFile(path=workspace_path(p), mime=mime if isinstance(mime, str) else None,
                  byte_len=_int(v.get("byte_len") or v.get("size_bytes") or v.get("size")),
                  width=_int(v.get("width")), height=_int(v.get("height")))


def find_files(v: Any, out: list[GwFile], depth: int = 0) -> list[GwFile]:
    if depth > 10 or v is None:
        return out
    if isinstance(v, list):
        for x in v:
            find_files(x, out, depth + 1)
        return out
    if not isinstance(v, dict):
        return out
    f = _file_of(v)
    if f:
        known = next((x for x in out if x.path == f.path), None)
        if known is None:
            out.append(f)
        else:  # keep the richest description of the same file
            known.mime = known.mime or f.mime
            known.byte_len = known.byte_len or f.byte_len
            known.width = known.width or f.width
            known.height = known.height or f.height
    for x in v.values():
        if isinstance(x, (dict, list)):
            find_files(x, out, depth + 1)
    return out


def last_turn(data: Any) -> GwTurn | None:
    """The newest user turn of a ``/chat/history`` reply and what followed it."""
    if not isinstance(data, dict):
        return None
    result = data.get("result")
    events = result.get("chat_events") if isinstance(result, dict) else None
    if not isinstance(events, list):
        return None
    turn: GwTurn | None = None
    for raw in events:
        if not isinstance(raw, dict):
            continue
        name = raw.get("event_name") or raw.get("event") or ""
        if name == "message.user":
            turn = GwTurn(user_text=str(raw.get("display_text") or ""))
            continue
        if turn is None:
            continue
        payload = raw.get("payload") if isinstance(raw.get("payload"), dict) else {}
        if name == "message.assistant":
            text = raw.get("display_text") if isinstance(raw.get("display_text"), str) else ""
            meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
            status = payload.get("status") or raw.get("status")
            if meta.get("message_kind") == "commentary":
                if text:
                    turn.commentary = f"{turn.commentary}\n\n{text}" if turn.commentary else text
            else:
                if text:
                    turn.answer = f"{turn.answer}\n\n{text}" if turn.answer else text
                turn.answer_ready = raw.get("display_text_ready") is True
                turn.answer_final = turn.answer_ready and status in TERMINAL
        elif name == "task.status":
            st = payload.get("status") or raw.get("status")
            if isinstance(st, str) and st:
                turn.status = st
        find_files(raw, turn.files)
    return turn


def wanted(kind: str, files: list[GwFile]) -> list[GwFile]:
    """Output files of ``kind``; the user's own uploads (workspace/user/...) never count."""
    want = "video/" if kind == "video" else "image/"
    ext = r"\.(mp4|mov|webm)$" if kind == "video" else r"\.(png|jpe?g|webp|gif)$"
    return [f for f in files if not f.path.startswith("/workspace/user/")
            and (f.mime.startswith(want) if f.mime else re.search(ext, f.path, re.I))]


# --- what a Muse error text means (muse4ai desktop/src/main/adapter/muse/httpProtocol.ts) ---
_ANOMALY = re.compile(
    r"unusual (activity|traffic|behaviou?r)|suspicious|temporarily (blocked|restricted|locked|"
    r"limited|suspended)|account (has been |is |was )?(restricted|locked|suspended|disabled|"
    r"banned)|automated (behaviou?r|requests|activity|queries)", re.I)
_LOGIN = re.compile(r"log ?in again|sign ?in again|session (has )?expired|not (logged|signed) in|"
                    r"unauthori[sz]ed|authentication required", re.I)
_QUOTA = re.compile(r"rate.?limit|too many requests|usage limit|limit (has been )?reached|"
                    r"out of (credits|quota)|quota exceeded", re.I)


def classify(status: int | None, text: str) -> str | None:
    """``quota`` | ``auth`` | ``anomaly`` | None (a plain technical failure)."""
    if _ANOMALY.search(text):
        return "anomaly"
    if status == 429 or _QUOTA.search(text):
        return "quota"
    if status in (401, 403) or _LOGIN.search(text):
        return "auth"
    return None
