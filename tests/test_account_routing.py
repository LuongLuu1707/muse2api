"""Định tuyến tài khoản: meta["kinds"] giới hạn loại việc, header X-Muse-Account ghim 1 tài khoản."""

import pytest

from muse2api.accounts.model import Account
from muse2api.accounts.pool import AccountPool, allows_kind
from muse2api.services.routing import pinned_account


def _pool(tmp_path, *accs):
    from muse2api.accounts.store import JsonAccountStore
    pool = AccountPool(JsonAccountStore(tmp_path / "a.json"), max_concurrency=2, acquire_timeout=0.2)
    for a in accs:
        pool._accounts[a.id] = a
    return pool


def test_allows_kind():
    a = Account(id="a", meta={"kinds": ["image", "chat"]})
    assert allows_kind(a, "image") and allows_kind(a, None) and not allows_kind(a, "video")
    assert allows_kind(Account(id="b"), "video")


@pytest.mark.asyncio
async def test_kinds_and_pin(tmp_path):
    old = Account(id="old", label="Muse chính", meta={"kinds": ["image", "chat"]})
    new = Account(id="new", label="Muse 2")
    pool = _pool(tmp_path, old, new)
    for _ in range(3):
        acc = await pool.acquire(kind="video")
        assert acc.id == "new"
        await pool.release(acc)
    token = pinned_account.set("Muse chính")
    try:
        acc = await pool.acquire(kind="image")
        assert acc.id == "old"
        await pool.release(acc)
        assert not pool.has_alternative(["old"], "image")
    finally:
        pinned_account.reset(token)
