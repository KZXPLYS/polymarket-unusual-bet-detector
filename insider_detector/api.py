"""Thin client for Polymarket's public Data API v2 (no key, read-only)."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

USER_AGENT = "polymarket-unusual-bet-detector/0.1"


class ApiError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _urllib_fetch(url: str, timeout: float):
    """Return (status, headers dict, body bytes); HTTP errors are returned, not raised."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers.items()) if err.headers else {}, err.read()


class DataApi:
    def __init__(self, base: str = "https://data-api.polymarket.com/v2", requests_per_second: float = 5.0,
                 timeout: float = 30.0, max_retries: int = 4, fetch=None, sleep=time.sleep,
                 clock=time.monotonic):
        self.base = base.rstrip("/")
        self.min_interval = 1.0 / requests_per_second if requests_per_second > 0 else 0.0
        self.timeout = timeout
        self.max_retries = max_retries
        self._fetch = fetch or _urllib_fetch
        self._sleep = sleep
        self._clock = clock
        self._lock = threading.Lock()
        self._next_slot = 0.0
        self.calls = 0

    # -- transport ---------------------------------------------------------
    def _throttle(self):
        """Hand out evenly spaced send times; safe to call from several threads."""
        with self._lock:
            self.calls += 1
            if self.min_interval <= 0:
                return
            now = self._clock()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self.min_interval
        if slot > now:
            self._sleep(slot - now)

    def get(self, path: str, params: dict | None = None) -> dict:
        clean = {k: v for k, v in (params or {}).items() if v is not None}
        url = self.base + path + ("?" + urllib.parse.urlencode(clean) if clean else "")
        last = "no attempt made"
        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                status, headers, body = self._fetch(url, self.timeout)
            except (urllib.error.URLError, TimeoutError, OSError) as err:
                last = f"network error: {err}"
                self._sleep(min(2 ** attempt, 30))
                continue
            if status == 200:
                return json.loads(body)
            last = f"HTTP {status}: {body[:200]!r}"
            if status in (429, 500, 502, 503, 504):
                retry_after = next((v for k, v in headers.items() if k.lower() == "retry-after"), None)
                try:
                    delay = float(retry_after)
                except (TypeError, ValueError):
                    delay = float(min(2 ** attempt, 30))
                self._sleep(min(delay, 60.0))
                continue
            raise ApiError(f"{path}: {last}", status)
        raise ApiError(f"{path}: gave up after {self.max_retries + 1} attempts ({last})")

    def pages(self, path: str, params: dict, max_pages: int | None = None):
        """Yield (rows, has_more) page by page.

        The cursor carries only its seek anchor, so the same filters are
        re-sent on every page (changing one mid-walk re-anchors silently).
        """
        cursor = None
        n = 0
        while True:
            query = dict(params)
            if cursor:
                query["cursor"] = cursor
            body = self.get(path, query)
            pag = body.get("pagination") or {}
            cursor = pag.get("next_cursor")
            n += 1
            more = bool(cursor)
            yield body.get("data") or [], more
            if not more or (max_pages is not None and n >= max_pages):
                return

    # -- endpoints ---------------------------------------------------------
    def tape_pages(self, min_fill_usd: float, max_pages: int | None = None, page_size: int = 1000):
        """Newest-first market-wide BUY fills of at least `min_fill_usd`."""
        params = {"limit": page_size, "side": "BUY", "filter_type": "CASH", "filter_amount": min_fill_usd}
        return self.pages("/trades", params, max_pages)

    def user_stats(self, wallet: str) -> dict | None:
        return self.get("/user-stats", {"user": wallet}).get("data")

    def user_trades(self, wallet: str, end_ts: int, limit: int = 1000) -> tuple[list, bool]:
        """A wallet's newest fills up to `end_ts` (taker and maker). Returns (rows, truncated)."""
        params = {"user": wallet, "limit": limit, "start": 1, "end": end_ts, "taker_only": "false"}
        body = self.get("/trades", params)
        pag = body.get("pagination") or {}
        return body.get("data") or [], bool(pag.get("has_more"))

    def holders(self, condition_id: str, limit: int = 20) -> list:
        return self.get("/holders", {"condition": condition_id, "limit": limit}).get("data") or []

    def tokens(self, token_ids: list[str]) -> list:
        """Resolution state for up to 50 outcome tokens per call."""
        out = []
        for i in range(0, len(token_ids), 50):
            chunk = token_ids[i:i + 50]
            out.extend(self.get("/tokens", {"token_id": ",".join(chunk)}).get("data") or [])
        return out
