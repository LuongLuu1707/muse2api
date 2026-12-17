"""Offline tests for the gateway (http) driver: wire format, Noise, history parsing."""

from __future__ import annotations

import asyncio

from muse2api.drivers.http.events import classify, last_turn, wanted, workspace_path
from muse2api.drivers.http.gateway import GatewayClient, Stream
from muse2api.drivers.http.noise import initiator_handshake, responder_handshake
from muse2api.drivers.http.proto import (
    decode_fields,
    field_bytes,
    field_string,
    field_varint,
    get_bytes,
    get_str,
    num,
)


def test_proto_roundtrip():
    buf = field_varint(1, 300) + field_string(2, "héllo") + field_bytes(3, b"\x00\x01")
    f = decode_fields(buf)
    assert num(f, 1) == 300
    assert get_str(f, 2) == "héllo"
    assert get_bytes(f, 3) == b"\x00\x01"


async def _pair():
    a2b: asyncio.Queue = asyncio.Queue()
    b2a: asyncio.Queue = asyncio.Queue()

    async def exchange(m1: bytes) -> bytes:
        await a2b.put(m1)
        return await b2a.get()

    async def deliver(m3: bytes) -> None:
        await a2b.put(m3)

    async def b_send(m: bytes) -> None:
        await b2a.put(m)

    ini, (resp, payload1) = await asyncio.gather(
        initiator_handshake(exchange, deliver, b"hello"),
        responder_handshake(a2b.get, b_send, field_bytes(9, b"x")))
    return ini, resp, payload1


async def test_noise_handshake_and_transport():
    ini, resp, payload1 = await _pair()
    assert payload1 == b"hello"
    for i in range(3):
        msg = f"frame {i}".encode()
        assert resp.recv.decrypt(b"", ini.send.encrypt(b"", msg)) == msg
        assert ini.recv.decrypt(b"", resp.send.encrypt(b"", msg)) == msg


async def test_client_parses_chunked_head_and_body():
    ini, resp, _ = await _pair()
    c = GatewayClient({})
    c._tx = ini
    st = Stream(id=7, kind="ndjson", limit=1 << 20)
    c._streams[7] = st

    def frame(inner: bytes, cid: int, parts: int = 1) -> list[bytes]:
        whole = field_bytes(1, inner)
        size = -(-len(whole) // parts)
        out = []
        for i in range(parts):
            fr = field_varint(1, cid) + field_varint(2, i) + field_varint(3, parts) \
                + field_bytes(4, whole[i * size:(i + 1) * size])
            out.append(resp.send.encrypt(b"", fr))
        return out

    head = field_varint(1, 200) + field_bytes(2, field_string(1, "content-type")
                                              + field_string(2, "application/x-ndjson")) \
        + field_bytes(3, b'{"event":"a"}\n{"ev')
    for raw in frame(field_varint(1, 7) + field_bytes(3, head), cid=11, parts=3):
        c._on_transport(raw)
    assert st.status == 200 and st.header("Content-Type") == "application/x-ndjson"
    assert st.records == [{"event": "a"}] and not st.done
    body = field_bytes(1, b'ent":"b"}\n{"ok":true}') + field_varint(2, 1)
    for raw in frame(field_varint(1, 7) + field_bytes(4, body), cid=12):
        c._on_transport(raw)
    assert st.done and st.records[-2:] == [{"event": "b"}, {"ok": True}]
    assert st.last == {"ok": True}


HISTORY = {"ok": True, "result": {"chat_events": [
    {"event_name": "message.user", "display_text": "Generate a video: x",
     "resources": [{"path": "sandbox://workspace/user/files/ref.png", "mime": "image/png"}]},
    {"event_name": "message.assistant", "display_text": "On it.", "display_text_ready": True,
     "payload": {"status": "completed", "metadata": {"message_kind": "commentary"}}},
    {"event_name": "message.assistant", "display_text": "Video xong.", "display_text_ready": True,
     "payload": {"status": "completed", "metadata": {"message_kind": "message"}}},
    {"event_name": "delta.presentation", "display_text": "video", "payload": {"data": {"videos": [{
        "byte_len": 4550643, "height": 1280, "width": 720, "mime": "video/mp4", "missing": False,
        "path": "sandbox://workspace/imagine_media/clip.mp4",
        "variants": {"original": "https://vm.metaaivm.com/media/raw/workspace/imagine_media/clip.mp4"},
    }]}}},
]}}


def test_last_turn_answer_files_and_done():
    t = last_turn(HISTORY)
    assert t is not None
    assert t.answer == "Video xong." and t.commentary == "On it."
    assert t.looks_done()
    vids = wanted("video", t.files)
    assert [f.path for f in vids] == ["/workspace/imagine_media/clip.mp4"]
    assert vids[0].byte_len == 4550643 and vids[0].width == 720
    assert wanted("image", t.files) == []  # the user's own attachment is not an output


def test_running_turn_is_not_done():
    h = {"result": {"chat_events": [
        {"event_name": "message.user", "display_text": "hi"},
        {"event_name": "task.status", "payload": {"status": "running"}},
        {"event_name": "message.assistant", "display_text": "partial", "display_text_ready": True,
         "payload": {"status": "completed"}},
    ]}}
    assert not last_turn(h).looks_done()


def test_workspace_path_and_classify():
    assert workspace_path("sandbox://workspace/a/b.mp4") == "/workspace/a/b.mp4"
    assert workspace_path("https://h/media/raw/workspace/a.png?x=1") == "/workspace/a.png"
    assert classify(429, "") == "quota"
    assert classify(None, "You have reached your usage limit") == "quota"
    assert classify(401, "") == "auth"
    assert classify(None, "unusual activity detected") == "anomaly"
    assert classify(500, "boom") is None


def test_user_uploads_are_never_outputs():
    from muse2api.drivers.http.events import GwFile
    files = [GwFile("/workspace/user/files/ref_1.png", "image/png"),
             GwFile("/workspace/imagine_media/out.webp", "image/webp")]
    assert [f.path for f in wanted("image", files)] == ["/workspace/imagine_media/out.webp"]
