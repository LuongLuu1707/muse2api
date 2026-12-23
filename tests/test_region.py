"""Video by country: the egress check, refusal wording, and "draft" videos made from a still."""

from __future__ import annotations

import asyncio
import time

import httpx
import pytest

from muse2api.accounts import Account, AccountPool, JsonAccountStore
from muse2api.config import Settings
from muse2api.drivers.base import MediaResult, VideoRequest
from muse2api.drivers.browser.driver import BrowserDriver, _Tab
from muse2api.drivers.http import driver as http_mod
from muse2api.drivers.http.events import GwFile, GwTurn
from muse2api.errors import UpstreamRegionBlocked, UpstreamVideoLimit
from muse2api.services.gateway import Gateway
from muse2api.upstream import egress as egress_mod
from muse2api.upstream import muse
from muse2api.upstream.egress import Egress

# Verbatim from muse.ai threads, 2026-12-21/22.
REFUSALS = [
    "Sorry — I couldn't produce the 5-second 9:16 video, as video generation isn't available for "
    "this account in its country or region.",
    "it only contains the source image and notes because generation was unavailable for this "
    "account in its region.",
    "AI video generation isn't available in your country or region, so I made this 9:16, 5-second "
    "draft instead — the model mid-turn in the bright studio",
    "lần này mình không tạo được video — tính năng tạo video hiện không khả dụng ở quốc gia/khu "
    "vực của tài khoản này, nên không có file MP4",
    "I couldn't generate that video — video generation isn't available for this account in your "
    "country or region, so retrying won't help.",
    "Mình chưa tạo được clip này — tính năng tạo video hiện không khả dụng cho tài khoản ở khu vực "
    "này, nên thử lại cũng sẽ không qua được.",
]
VIDEO = {"tid": "hatch-chat-attachment-presentation-video", "kind": "video", "src": "blob:v"}
NO_BASE = {"agentCount": 0, "attachments": []}


@pytest.mark.parametrize("text", REFUSALS + ["Video isn\u2019t supported in your region yet."])
def test_refusal_wording(text):
    assert muse.region_refusal([text], has_media=False) == text
    assert muse.region_refusal(["Working on it", text], has_media=True) == text


@pytest.mark.parametrize("text", [
    "", "Here's your video — a red ceramic coffee mug on a wooden table by a window.",
    "A drone shot over the wine region, 5 seconds.",
    "The file isn't available yet. I'll render the mountain region next.",
    "Đang tạo video cho bạn — ly cà phê đỏ ở khu vực cửa sổ.",
])
def test_ordinary_replies_are_not_refusals(text):
    assert muse.region_refusal([text], has_media=False) is None


# Both live, 2026-12-22. The first try cleared while the account was also connected from the US;
# with no US connection every retry failed and the reply ended in a draft.
RETRIED = ("First attempt hit a region error, but that cleared on retry earlier today — so I'm "
           "retrying the paper boat video now and will attach the final file here when it's ready.")
GAVE_UP = [
    "Got it — 9:16, 5-second video of a yellow kite over a green hill. Generating it now.",
    RETRIED,
    "That retry hit the same region error, so I'm trying once more with a fresh generation.",
    "I retried the real generation several times — it kept returning the region error, despite your "
    "other videos succeeding today — so I made you this 9:16, 5-second draft from the reference "
    "image instead. It's an animated still with a slow handheld-style sway.",
    "Yellow kite draft video",
    "Want me to keep trying for the real one?",
]


def test_a_draft_after_several_retries_is_a_refusal():
    assert muse.region_refusal(GAVE_UP, has_media=True) == GAVE_UP[3]
    assert muse.region_refusal(GAVE_UP[:4] + GAVE_UP[5:], has_media=True) == GAVE_UP[3]


def test_a_refusal_followed_by_the_real_video_is_not_a_refusal():
    assert muse.region_refusal([RETRIED, "Here's your video"], has_media=True) is None
    assert muse.region_refusal([RETRIED, "Here's your video"], has_media=False) == RETRIED
    assert muse.region_refusal([REFUSALS[0], "Here's the draft MP4 — an animated still"],
                               has_media=True) == REFUSALS[0]


# ---------------------------------------------------------------- browser driver
class _Session:
    closed = False

    def __init__(self, states):
        self.states = states

    async def evaluate(self, expr, **_):
        return self.states.pop(0) if len(self.states) > 1 else self.states[0]


@pytest.fixture
def browser(tmp_path, monkeypatch):
    import muse2api.drivers.browser.driver as mod

    real_sleep = asyncio.sleep
    monkeypatch.setattr(mod.asyncio, "sleep", lambda s: real_sleep(0))
    return BrowserDriver(Settings(_env_file=None, data_dir=tmp_path))


def _state(texts, *, generating=False, attachments=()):
    return {"agentCount": len(texts), "agentTexts": texts, "lastText": texts[-1] if texts else "",
            "generating": generating, "attachments": list(attachments)}


async def _wait(driver, states, base=NO_BASE, kind="video"):
    tab = _Tab("a0", "ctx", "t", _Session(states))
    return await asyncio.wait_for(driver._wait_media(tab, base, kind, 30, None, None), 5)


async def test_browser_rejects_a_draft_that_comes_with_a_refusal(browser):
    with pytest.raises(UpstreamRegionBlocked, match="country or region"):
        await _wait(browser, [_state([REFUSALS[2]], attachments=[VIDEO])])


async def test_browser_waits_for_the_sentence_that_follows_the_file(browser):
    with pytest.raises(UpstreamRegionBlocked):
        await _wait(browser, [_state(["Working on it"], generating=True, attachments=[VIDEO]),
                              _state(["Working on it", REFUSALS[0]], attachments=[VIDEO])])


async def test_browser_waits_out_a_retry_after_a_region_error(browser):
    assert await _wait(browser, [_state([RETRIED], generating=True),
                                 _state([RETRIED, "Here's your video"], attachments=[VIDEO]),
                                 ]) == VIDEO


# Live, 2026-12-23: the page looked idle between the first try and the retry.
RETRYING = "That first try hit a region error, so I'm retrying the real video once now."


@pytest.mark.parametrize("text", [RETRYING, RETRIED, GAVE_UP[2]])
async def test_browser_waits_for_an_announced_retry_while_the_page_looks_idle(browser, text):
    assert await _wait(browser, [_state([text]), _state([text]), _state([text], generating=True),
                                 _state([text, "Here's your video"], attachments=[VIDEO])]) == VIDEO


async def test_browser_gives_up_on_a_retry_that_never_comes(browser, monkeypatch):
    monkeypatch.setitem(browser._MEDIA_GRACE, "video", 0.05)
    with pytest.raises(UpstreamRegionBlocked, match="retrying the real video"):
        await _wait(browser, [_state([RETRYING])])


# Live, 2026-12-23: chat and images went on working on the account.
LIMITS = [
    "I don't have a final video file to attach for this one — generation stopped because the 7-day "
    "video limit was reached, so no MP4 was produced.\n\nI can try again later when the limit resets.",
    "The real video didn't generate this time — the 7-day video limit has been reached. Want a still "
    "image of the beige linen shirt instead?",
]


@pytest.mark.parametrize("text", LIMITS)
async def test_browser_reports_a_used_up_video_allowance_at_once(browser, monkeypatch, text):
    async def send(tab, text):
        raise AssertionError("asked for a file that cannot exist")

    monkeypatch.setattr(browser, "_send", send)
    with pytest.raises(UpstreamVideoLimit, match="7-day video limit"):
        await _wait(browser, [_state(["On it", text])])
    assert await _wait(browser, [_state([text], attachments=[VIDEO])]) == VIDEO


async def test_a_used_up_video_allowance_leaves_chat_and_images_alone(tmp_path):
    pool = AccountPool(JsonAccountStore(tmp_path / "a.json"))
    for i in ("a0", "a1"):
        await pool.upsert(Account(id=i, cookies={"hatch_sess": "s"}))
    acc = pool.get("a0")
    await pool.release(acc, UpstreamVideoLimit(LIMITS[0]))
    assert acc.is_available(time.time())
    assert {a.id for a in pool._candidates((), "video")[0]} == {"a1"}
    assert {a.id for a in pool._candidates((), "image")[0]} == {"a0", "a1"}


def test_only_an_announced_retry_leaves_the_outcome_open():
    assert not any(muse.is_retrying(t) for t in [*REFUSALS, GAVE_UP[3]])


async def test_browser_text_refusal_is_not_asked_for_an_attachment(browser, monkeypatch):
    async def send(tab, text):
        raise AssertionError("asked for a file that cannot exist")

    monkeypatch.setattr(browser, "_send", send)
    with pytest.raises(UpstreamRegionBlocked):
        await _wait(browser, [_state([REFUSALS[3]])])


async def test_browser_takes_a_real_video_and_ignores_earlier_replies(browser):
    base = {"agentCount": 1, "attachments": []}
    state = _state([REFUSALS[0], "Here's your video"], attachments=[VIDEO])
    assert await _wait(browser, [state], base) == VIDEO


POSTER = {"tid": "hatch-chat-attachment-presentation-video", "kind": "image", "src": "blob:p"}


async def test_browser_opens_a_video_that_is_shown_as_a_poster(browser, monkeypatch):
    from muse2api.drivers.browser import dom

    opened = []

    class Session(_Session):
        async def evaluate(self, expr, **_):
            if expr == dom.OPEN_LAST_VIDEO:
                opened.append(True)
                return True
            if expr == dom.DIALOG_VIDEO:
                return {"src": "blob:v", "kind": "video", "w": 720, "h": 1280}
            return await super().evaluate(expr)

    async def wait(state):
        tab = _Tab("a0", "ctx", "t", Session([state]))
        return await asyncio.wait_for(browser._wait_media(tab, NO_BASE, "video", 30, None, None), 5)

    got = await wait(_state(["Here's your video"], attachments=[POSTER]))
    assert (got["src"], got["dialog"], opened) == ("blob:v", True, [True])
    with pytest.raises(UpstreamRegionBlocked):
        await wait(_state([REFUSALS[2]], attachments=[POSTER]))
    assert opened == [True]


async def test_browser_keeps_a_slow_video_open_until_it_has_loaded(browser, monkeypatch):
    from muse2api.drivers.browser import dom

    polls, escapes = [], []

    class Session(_Session):
        async def evaluate(self, expr, **_):
            if expr == dom.OPEN_LAST_VIDEO:
                return True
            polls.append(expr)
            return {"src": "blob:v", "kind": "video"} if len(polls) > 100 else None  # 50 s at 0.5 s

    async def escape(_tab):
        escapes.append(True)

    monkeypatch.setattr(browser, "_escape", escape)
    got = await browser._open_video(_Tab("a0", "ctx", "t", Session([])))
    assert (got["src"], escapes) == ("blob:v", [])


# ---------------------------------------------------------------- http driver
async def _follow(tmp_path, monkeypatch, turn, kind="video"):
    drv = http_mod.HttpDriver(Settings(_env_file=None, data_dir=tmp_path))

    async def nothing(*_a, **_k):
        return None

    async def history(*_a, **_k):
        return turn

    real_sleep = asyncio.sleep
    monkeypatch.setattr(http_mod.asyncio, "sleep", lambda s: real_sleep(0))
    monkeypatch.setattr(drv, "_client", nothing)
    monkeypatch.setattr(drv, "_subscribe", nothing)
    monkeypatch.setattr(drv, "_history_turn", history)
    return await asyncio.wait_for(
        drv._follow_media(Account(id="a0"), "s", kind, 30, None, None), 5)


async def test_http_rejects_a_draft_and_takes_a_real_video(tmp_path, monkeypatch):
    files = [GwFile("/workspace/your_files/draft-9x16-5s.mp4", mime="video/mp4")]
    done = {"answer_ready": True, "answer_final": True, "status": "completed", "files": files}
    with pytest.raises(UpstreamRegionBlocked):
        await _follow(tmp_path, monkeypatch, GwTurn(answer=REFUSALS[2], **done))
    with pytest.raises(UpstreamRegionBlocked):
        await _follow(tmp_path, monkeypatch,
                      GwTurn(answer="Here's the draft MP4", commentary=REFUSALS[1], **done))
    for commentary in ("", RETRIED):
        assert await _follow(tmp_path, monkeypatch, GwTurn(
            answer="Here's your video", commentary=commentary, **done)) == files


async def test_http_reports_a_used_up_video_allowance(tmp_path, monkeypatch):
    done = {"answer_ready": True, "answer_final": True, "status": "completed", "files": []}
    with pytest.raises(UpstreamVideoLimit):
        await _follow(tmp_path, monkeypatch, GwTurn(answer=LIMITS[1], **done))


async def test_http_waits_for_an_announced_retry(tmp_path, monkeypatch):
    done = {"answer_ready": True, "answer_final": True, "status": "completed"}
    monkeypatch.setitem(http_mod.MEDIA_GRACE_S, "video", 0.05)
    started = asyncio.get_event_loop().time()
    with pytest.raises(UpstreamRegionBlocked):
        await _follow(tmp_path, monkeypatch, GwTurn(answer=RETRYING, files=[], **done))
    assert asyncio.get_event_loop().time() - started >= 0.05


# ---------------------------------------------------------------- egress
def _egress(monkeypatch, answers, country="us", **kw):
    e = Egress("http://127.0.0.1:1", country, poll=0, **{"wait": 0, **kw})

    async def lookup():
        return answers.pop(0) if len(answers) > 1 else answers[0]

    monkeypatch.setattr(e, "_lookup", lookup)
    return e


async def test_wrong_country_and_dead_proxy_have_their_own_codes(monkeypatch):
    with pytest.raises(UpstreamRegionBlocked, match="in VN; video needs US") as wrong:
        await _egress(monkeypatch, ["VN"]).require_video_country()
    assert (wrong.value.code, wrong.value.retryable) == ("region_blocked", False)
    with pytest.raises(UpstreamRegionBlocked) as down:
        await _egress(monkeypatch, [None]).require_video_country()
    assert down.value.code == "egress_down"


async def test_a_reconnecting_tunnel_gets_time_to_come_back(monkeypatch):
    await _egress(monkeypatch, [None, None, "US"], wait=5).require_video_country()


async def test_any_country_of_the_list_will_do(monkeypatch):
    for seen, ok in (("JP", True), ("US", True), ("KR", False)):
        e = _egress(monkeypatch, [seen], country="jp, US")
        assert (await e.snapshot())["video_ok"] is ok
    with pytest.raises(UpstreamRegionBlocked, match="needs JP or US"):
        await _egress(monkeypatch, ["KR"], country="jp, US").require_video_country()


async def test_the_country_is_cached_but_a_failure_is_not(monkeypatch):
    e = _egress(monkeypatch, [None, "US", "VN"])
    assert [await e.country() for _ in range(3)] == [None, "US", "US"]
    assert await e.country(fresh=True) == "VN"


async def test_no_required_country_means_no_check():
    e = Egress()
    await e.require_video_country()
    assert await e.snapshot() == {"proxied": False, "country": None, "video_country": None,
                                  "video_ok": True, "checked_at": 0.0}


async def test_lookup_reads_the_trace_through_the_proxy(monkeypatch):
    seen = {}

    class Client:
        def __init__(self, **kw):
            seen.update(kw)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def get(self, url):
            return httpx.Response(200, text="fl=1\nloc=US\ntls=TLSv1.3\n")

    monkeypatch.setattr(egress_mod.httpx, "AsyncClient", Client)
    assert await Egress("socks5://127.0.0.1:9").country() == "US"
    assert seen["proxy"] == "socks5://127.0.0.1:9"


async def test_video_is_checked_before_an_account_is_used_and_images_are_not(monkeypatch):
    calls = []

    class Driver:
        requires_account = False

        async def generate_video(self, acc, req):
            calls.append("video")
            return MediaResult(data=b"", mime="video/mp4", kind="video")

        async def generate_image(self, acc, req):
            calls.append("image")
            return []

    class Pool:
        @staticmethod
        def all():
            return []

    gw = Gateway(Pool(), Driver(), egress=_egress(monkeypatch, ["VN"]))
    with pytest.raises(UpstreamRegionBlocked):
        await gw.generate_video(VideoRequest(prompt="x", model="m"))
    await gw.generate_image(None)
    assert calls == ["image"]


@pytest.mark.parametrize("refusals", [1, 2, 3])
async def test_a_random_country_refusal_is_tried_again(monkeypatch, refusals):
    calls = []

    class Driver:
        requires_account = False

        async def generate_video(self, acc, req):
            calls.append("video")
            if len(calls) <= refusals:
                raise UpstreamRegionBlocked(REFUSALS[3])
            return MediaResult(data=b"v", mime="video/mp4", kind="video")

    class Pool:
        @staticmethod
        def all():
            return []

    gw = Gateway(Pool(), Driver(), egress=_egress(monkeypatch, ["US"] * 9))
    req = VideoRequest(prompt="x", model="m")
    if refusals == 3:
        with pytest.raises(UpstreamRegionBlocked):
            await gw.generate_video(req)
    else:
        assert (await gw.generate_video(req)).data == b"v"
    assert len(calls) == min(refusals + 1, 3)


@pytest.mark.parametrize("cls", [BrowserDriver, http_mod.HttpDriver])
async def test_session_renewal_uses_the_configured_proxy(cls, tmp_path, monkeypatch):
    seen = []

    async def renew(cookies, *, proxy=None, **_):
        seen.append(proxy)
        return muse.SessionInfo(ok=True, cookies={}, cookie_expires={}, meta={})

    monkeypatch.setattr(muse, "renew_session", renew)
    for proxy in ("http://127.0.0.1:18670", ""):
        await cls(Settings(_env_file=None, data_dir=tmp_path, browser_proxy=proxy)).renew_session(
            Account(id="a0"))
    assert seen == ["http://127.0.0.1:18670", None]
