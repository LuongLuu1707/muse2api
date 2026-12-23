"""Which country muse.ai sees this gateway in.

muse.ai decides whether an account may generate video from the IP of the request, so
the gateway checks its own way out (through ``browser_proxy`` when set) instead of
finding out from a refusal several minutes and one paid turn later.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx

from ..errors import UpstreamRegionBlocked

log = logging.getLogger(__name__)

TRACE_URL = "https://www.cloudflare.com/cdn-cgi/trace"


class Egress:
    def __init__(self, proxy: str = "", video_country: str = "", *, ttl: float = 60.0,
                 wait: float = 90.0, poll: float = 5.0) -> None:
        self.proxy = proxy
        # One country or a comma list ("JP,US"): any of them will do.
        self.video_countries = [c.strip().upper() for c in video_country.split(",") if c.strip()]
        self.video_country = ",".join(self.video_countries)
        self.ttl, self.wait, self.poll = ttl, wait, poll
        self._country: str | None = None
        self._checked_at = 0.0
        self._lock = asyncio.Lock()

    async def _lookup(self) -> str | None:
        try:
            async with httpx.AsyncClient(proxy=self.proxy or None, timeout=8.0) as client:
                resp = await client.get(TRACE_URL)
        except (httpx.HTTPError, OSError) as exc:
            log.warning("egress check failed: %s", type(exc).__name__)
            return None
        fields = dict(line.split("=", 1) for line in resp.text.splitlines() if "=" in line)
        return fields.get("loc") or None

    async def country(self, *, fresh: bool = False) -> str | None:
        """Two-letter country of the way out, None when it cannot be reached."""
        async with self._lock:
            # A failed check is not cached: the tunnel may be back a second later.
            if fresh or self._country is None or time.time() - self._checked_at > self.ttl:
                self._country = await self._lookup()
                self._checked_at = time.time()
            return self._country

    async def snapshot(self) -> dict[str, Any]:
        # Nothing configured: no reason to call out on every status request.
        country = await self.country() if self.proxy or self.video_country else None
        return {"proxied": bool(self.proxy), "country": country,
                "video_country": self.video_country or None,
                "video_ok": not self.video_countries or country in self.video_countries,
                "checked_at": self._checked_at}

    async def require_video_country(self) -> None:
        """Raise unless video may be generated from here. A tunnel that is reconnecting
        gets ``wait`` seconds to come back; a wrong country is final."""
        if not self.video_country:
            return
        deadline = time.monotonic() + self.wait
        country = await self.country()
        while country is None and time.monotonic() < deadline:
            await asyncio.sleep(self.poll)
            country = await self.country(fresh=True)
        if country in self.video_countries:
            return
        if country is None:
            raise UpstreamRegionBlocked("the network path to muse.ai is down (proxy not answering)",
                                        code="egress_down")
        raise UpstreamRegionBlocked(
            f"muse.ai would see this gateway in {country}; video needs {self.video_country.replace(',', ' or ')}")
