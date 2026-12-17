"""Noise_XX_25519_AESGCM_SHA256 initiator (and a test-only responder).

Ported from muse4ai (MIT, desktop/src/shared/gateway/noise.ts); interoperates
with the muse.ai gateway responder.
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

PROTOCOL_NAME = b"Noise_XX_25519_AESGCM_SHA256"


class HandshakeError(Exception):
    def __init__(self, message: str, step: str) -> None:
        super().__init__(message)
        self.step = step  # message2 | challenge | crypto


def _hkdf(ck: bytes, ikm: bytes, n: int) -> list[bytes]:
    temp = hmac.new(ck, ikm, hashlib.sha256).digest()
    out: list[bytes] = []
    prev = b""
    for i in range(1, n + 1):
        prev = hmac.new(temp, prev + bytes([i]), hashlib.sha256).digest()
        out.append(prev)
    return out


class CipherState:
    def __init__(self, k: bytes | None = None) -> None:
        self.init(k)

    def init(self, k: bytes | None) -> None:
        self.k = k
        self.n = 0
        self._aes = AESGCM(k) if k else None

    def _iv(self) -> bytes:
        return b"\x00" * 4 + self.n.to_bytes(8, "big")

    def encrypt(self, ad: bytes, pt: bytes) -> bytes:
        if not self._aes:
            return pt
        c = self._aes.encrypt(self._iv(), pt, ad)
        self.n += 1
        return c

    def decrypt(self, ad: bytes, ct: bytes) -> bytes:
        if not self._aes:
            return ct
        p = self._aes.decrypt(self._iv(), ct, ad)
        self.n += 1
        return p


class SymmetricState:
    def __init__(self) -> None:
        name = PROTOCOL_NAME.ljust(32, b"\x00")
        self.h = name
        self.ck = name
        self.cs = CipherState()

    def mix_hash(self, data: bytes) -> None:
        self.h = hashlib.sha256(self.h + data).digest()

    def mix_key(self, ikm: bytes) -> None:
        self.ck, k = _hkdf(self.ck, ikm, 2)
        self.cs.init(k[:32])

    def encrypt_and_hash(self, pt: bytes) -> bytes:
        ct = self.cs.encrypt(self.h, pt)
        self.mix_hash(ct)
        return ct

    def decrypt_and_hash(self, ct: bytes) -> bytes:
        pt = self.cs.decrypt(self.h, ct)
        self.mix_hash(ct)
        return pt

    def split(self) -> tuple[CipherState, CipherState]:
        k1, k2 = _hkdf(self.ck, b"", 2)
        return CipherState(k1[:32]), CipherState(k2[:32])


def _keypair() -> tuple[X25519PrivateKey, bytes]:
    k = X25519PrivateKey.generate()
    return k, k.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)


def _dh(k: X25519PrivateKey, pub: bytes) -> bytes:
    return k.exchange(X25519PublicKey.from_public_bytes(pub))


@dataclass
class Transport:
    send: CipherState
    recv: CipherState


async def initiator_handshake(
    exchange: Callable[[bytes], Awaitable[bytes]],
    deliver: Callable[[bytes], Awaitable[None]],
    payload1: bytes,
    is_challenge: Callable[[bytes], bool] | None = None,
) -> Transport:
    ss = SymmetricState()
    ss.mix_hash(b"")  # empty prologue
    s, s_pub = _keypair()
    e, e_pub = _keypair()
    ss.mix_hash(e_pub)
    msg1 = e_pub + ss.encrypt_and_hash(payload1)
    m2 = await exchange(msg1)
    if len(m2) < 80:
        raise HandshakeError("handshake message 2 too short", "message2")
    re = m2[:32]
    ss.mix_hash(re)
    ss.mix_key(_dh(e, re))
    try:
        rs = ss.decrypt_and_hash(m2[32:80])
        ss.mix_key(_dh(e, rs))
        payload2 = ss.decrypt_and_hash(m2[80:])
    except Exception as exc:  # InvalidTag and friends
        raise HandshakeError(f"handshake decrypt failed: {exc!r}"[:120], "crypto") from exc
    if is_challenge and is_challenge(payload2):
        raise HandshakeError("gateway asked for a challenge", "challenge")
    out3 = ss.encrypt_and_hash(s_pub)
    ss.mix_key(_dh(s, re))
    tail = ss.encrypt_and_hash(b"")
    await deliver(out3 + tail)
    send, recv = ss.split()
    return Transport(send=send, recv=recv)


async def responder_handshake(
    receive: Callable[[], Awaitable[bytes]],
    send: Callable[[bytes], Awaitable[None]],
    payload2: bytes,
) -> tuple[Transport, bytes]:
    """XX responder (tests only: a fake gateway speaking the same protocol)."""
    ss = SymmetricState()
    ss.mix_hash(b"")
    s, s_pub = _keypair()
    e, e_pub = _keypair()
    m1 = await receive()
    re = m1[:32]
    ss.mix_hash(re)
    payload1 = ss.decrypt_and_hash(m1[32:])
    ss.mix_hash(e_pub)
    ss.mix_key(_dh(e, re))
    enc_s = ss.encrypt_and_hash(s_pub)
    ss.mix_key(_dh(s, re))
    enc_p = ss.encrypt_and_hash(payload2)
    await send(e_pub + enc_s + enc_p)
    m3 = await receive()
    rs = ss.decrypt_and_hash(m3[:48])
    ss.mix_key(_dh(e, rs))
    ss.decrypt_and_hash(m3[48:])
    c1, c2 = ss.split()
    return Transport(send=c2, recv=c1), payload1
