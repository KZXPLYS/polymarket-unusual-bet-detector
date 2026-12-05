"""Local read-only dashboard. Binds to 127.0.0.1 by default."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .backtest import build_report
from .config import Config
from .store import Store

STATIC = Path(__file__).parent / "static"


def make_handler(cfg: Config):
    cache = {"key": None, "report": None}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the console for scan output
            pass

        def _send(self, status: int, body: bytes, ctype: str):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, status: int = 200):
            self._send(status, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if url.path in ("/", "/index.html"):
                return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            if not url.path.startswith("/api/"):
                return self._json({"error": "not found"}, 404)
            store = Store(cfg.db_path)
            try:
                if url.path == "/api/summary":
                    return self._json({
                        "counts": store.counts(),
                        "last_scan_at": store.get_meta("last_scan_at"),
                        "settings": {k: getattr(cfg, k) for k in (
                            "min_bet_usd", "live_min_fill_usd", "flag_threshold", "scan_interval_s",
                            "concentration_lookback_days", "holders_limit", "exclude_slug_patterns")},
                        "bands": cfg.bands,
                    })
                if url.path == "/api/bets":
                    view = (query.get("view") or ["flagged"])[0]
                    limit = min(int((query.get("limit") or ["500"])[0]), 5000)
                    return self._json(store.bets(flagged=True if view == "flagged" else None, limit=limit))
                if url.path == "/api/report":
                    counts = store.counts()
                    key = (counts["bets"], counts["resolved"], counts["flagged"])
                    with lock:
                        if cache["key"] != key:
                            cache["report"] = build_report(store, cfg)
                            cache["key"] = key
                        # these analyses are produced by their own commands; attach the latest stored runs
                        return self._json({**cache["report"], "us_overlap": store.get_meta("us_overlap"),
                                           "follow": store.get_meta("follow"), "learn": store.get_meta("learn")})
                return self._json({"error": "not found"}, 404)
            finally:
                store.close()

    return Handler


def serve(cfg: Config) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((cfg.host, cfg.port), make_handler(cfg))
    return server
