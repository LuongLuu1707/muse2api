"""Minimal protobuf wire helpers for the muse.ai gateway frames.

Ported from muse4ai (MIT, desktop/src/shared/gateway/proto.ts). Only the wire
types the gateway uses are handled; anything else raises ProtoError.
"""

from __future__ import annotations

Fields = dict[int, list["int | bytes"]]


class ProtoError(Exception):
    pass


def varint(value: int) -> bytes:
    n = value & ((1 << 64) - 1) if value < 0 else value
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def field_varint(f: int, v: int) -> bytes:
    return varint(f << 3) + varint(v)


def field_bytes(f: int, b: bytes) -> bytes:
    return varint((f << 3) | 2) + varint(len(b)) + b


def field_string(f: int, s: str) -> bytes:
    return field_bytes(f, s.encode())


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    shift = 0
    val = 0
    for _ in range(10):
        if pos >= len(buf):
            raise ProtoError("truncated varint")
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not b & 0x80:
            return val, pos
        shift += 7
    raise ProtoError("varint too long")


def decode_fields(buf: bytes) -> Fields:
    out: Fields = {}
    pos = 0
    n = len(buf)
    while pos < n:
        key, pos = _read_varint(buf, pos)
        f, wt = key >> 3, key & 7
        if wt == 0:
            v, pos = _read_varint(buf, pos)
        elif wt == 2:
            ln, pos = _read_varint(buf, pos)
            if pos + ln > n:
                raise ProtoError("length overrun")
            v = bytes(buf[pos:pos + ln])
            pos += ln
        elif wt == 5:
            if pos + 4 > n:
                raise ProtoError("fixed32 overrun")
            v = bytes(buf[pos:pos + 4])
            pos += 4
        elif wt == 1:
            if pos + 8 > n:
                raise ProtoError("fixed64 overrun")
            v = bytes(buf[pos:pos + 8])
            pos += 8
        else:
            raise ProtoError(f"wire type {wt}")
        out.setdefault(f, []).append(v)
    return out


def num(f: Fields, k: int, d: int = 0) -> int:
    v = f.get(k, [None])[0]
    return v if isinstance(v, int) else d


def get_bytes(f: Fields, k: int) -> bytes | None:
    v = f.get(k, [None])[0]
    return v if isinstance(v, bytes) else None


def get_str(f: Fields, k: int) -> str:
    b = get_bytes(f, k)
    return b.decode(errors="replace") if b else ""
