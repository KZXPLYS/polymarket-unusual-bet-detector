"""Settings, with defaults that can be overridden by a config.json file."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


def _default_bands() -> dict:
    # Each band list is checked top to bottom; the first match wins.
    # "max" bands match when value <= limit, "min" bands when value >= limit.
    return {
        "new_wallet": {"max_points": 30, "kind": "max", "bands": [[3, 30], [7, 25], [30, 15]]},
        "thin_history": {"max_points": 20, "kind": "max", "bands": [[2, 20], [5, 14], [15, 6]]},
        "concentration": {"max_points": 20, "kind": "min", "bands": [[0.8, 20], [0.5, 12], [0.25, 6]]},
        "longshot": {"max_points": 15, "kind": "max", "bands": [[0.15, 15], [0.30, 10], [0.45, 4]]},
        "top_holder": {"max_points": 15, "kind": "max", "bands": [[1, 15], [3, 12], [10, 6]]},
    }


@dataclass
class Config:
    api_base: str = "https://data-api.polymarket.com/v2"
    db_path: str = "data/detector.sqlite"

    # Detection
    min_bet_usd: float = 2000.0        # a wallet's total buys on one outcome must reach this
    live_min_fill_usd: float = 500.0   # smallest single fill read from the live tape
    flag_threshold: float = 60.0       # normalized score (0-100) at which a bet is flagged
    min_available_points: int = 60     # below this much checkable evidence, never flag
    concentration_lookback_days: int = 30
    holders_limit: int = 20
    holder_check_max_age_hours: float = 6.0  # holder ranks are "now", so only checked for fresh bets
    history_limit: int = 1000
    exclude_slug_patterns: list = field(default_factory=lambda: [r"updown", r"up-or-down"])

    # Polling
    scan_interval_s: int = 60
    live_max_pages: int = 5
    requests_per_second: float = 15.0  # documented limit is 30/s on /v2/trades, 80/s overall
    workers: int = 8                   # parallel wallet lookups

    # Dashboard
    host: str = "127.0.0.1"
    port: int = 8792

    # Validation
    bootstrap_samples: int = 2000
    bootstrap_seed: int = 20261204

    bands: dict = field(default_factory=_default_bands)

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: str | Path | None = "config.json") -> Config:
    cfg = Config()
    if path is None:
        return cfg
    p = Path(path)
    if not p.is_file():
        return cfg
    raw = json.loads(p.read_text(encoding="utf-8"))
    known = {f.name for f in fields(Config)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"Unknown keys in {p}: {', '.join(unknown)}")
    for key, value in raw.items():
        setattr(cfg, key, value)
    return cfg
