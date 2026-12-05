"""Could someone who only saw a bet afterwards have profited by copying it?

The validation in backtest.py prices each bet at what the original wallet
paid. A follower cannot get that price: they see the trade on the public tape
and buy later, at whatever the market then shows, and pay a fee. This module
re-prices every bet at the international venue's price 5 minutes, 30 minutes
and 2 hours after the bet's last fill.

It also measures drift: how far the price moved towards the bet between the
wallet's entry and each delay. Informed buying should pull the price its way
whether or not the market has settled, so drift is a second, independent look
at the same question.

Limits: the price series is the venue's displayed price in 5-minute buckets,
not an executable quote, so a fixed cushion stands in for the half spread;
historical order-book depth is not published, so size and slippage are not
modelled; the fee uses the venue's highest standard taker rate for every market.
"""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor

from .api import ApiError, DataApi
from .backtest import _diff_line, _loo_line, _row, _versus, difference, group_stats
from .config import Config
from .store import Store

DELAYS = [300, 1800, 7200]
BUCKET = 300


def pick_control(bets: list[dict], limit: int) -> list[dict]:
    """A repeatable pseudo-random sample: order by a hash of the bet id."""
    ranked = sorted(bets, key=lambda b: hashlib.sha1(b["bet_id"].encode()).hexdigest())
    return ranked[:limit]


def price_after(points: list[dict], bet_ts: int, delay: int) -> tuple[float | None, str]:
    """Displayed price at the first 5-minute bucket starting `delay` or more after the bet.

    Returns (price, status) where status is "ok", "settled" (the market had
    already resolved by then: too late to follow) or "missing".
    """
    def is_settlement(p):   # the series' terminal point once a market has resolved
        return int(p.get("resolution_seconds", BUCKET)) == 0 and float(p["price"]) in (0.0, 1.0)

    target = bet_ts + delay
    ordered = sorted(points, key=lambda p: int(p["timestamp"]))
    later = [p for p in ordered if int(p["timestamp"]) >= target]
    if not later:
        # nothing after the delay: either the market was already over, or there is no data
        return (None, "settled") if ordered and is_settlement(ordered[-1]) else (None, "missing")
    point = later[0]
    price = float(point["price"])
    if is_settlement(point):
        return None, "settled"
    if not 0.0 < price < 1.0:
        return None, "settled"
    return price, "ok"


def entry_cost(price: float, half_spread: float, fee_rate: float) -> float:
    """What a taker pays per share: displayed price, plus a cushion for the spread, plus the fee."""
    paid = min(price + half_spread, 0.999)
    return paid + fee_rate * paid * (1.0 - paid)


def fetch_points(api: DataApi, bet: dict) -> list[dict] | None:
    start = int(bet["last_ts"])
    try:
        body = api.get("/prices-history", {"token_id": bet["token_id"], "start": start,
                                           "end": start + max(DELAYS) + 3 * BUCKET, "bucket_seconds": BUCKET})
    except ApiError:
        return None
    return body.get("data") or []


def collect(store: Store, api: DataApi, bets: list[dict], workers: int = 8, log=print) -> dict[str, list]:
    """Price series after each bet, from the local cache or the API (network in worker threads)."""
    have = store.follow_points([b["bet_id"] for b in bets])
    todo = [b for b in bets if b["bet_id"] not in have]
    log(f"  price series: {len(have)} cached, {len(todo)} to fetch")
    # Results are buffered and written in short bursts: a write transaction left open
    # across network calls would lock the database against every other process.
    buffer = []

    def flush():
        for bet_id, points in buffer:
            store.put_follow_points(bet_id, points, commit=False)
        store.commit()
        buffer.clear()

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for i, (bet, points) in enumerate(zip(todo, pool.map(lambda b: fetch_points(api, b), todo)), start=1):
            if points is not None:
                buffer.append((bet["bet_id"], points))
                have[bet["bet_id"]] = points
            if i % 200 == 0:
                flush()
                log(f"  fetched {i}/{len(todo)}")
    flush()
    return have


def build_follow(store: Store, cfg: Config, api: DataApi | None = None, control: int = 4000,
                 half_spread: float = 0.01, fee_rate: float = 0.05, log=print, now=time.time) -> dict:
    api = api or DataApi(cfg.api_base, cfg.requests_per_second)
    settled = store.bets(resolved=True)
    flagged = [b for b in settled if b["flagged"]]
    rest = pick_control([b for b in settled if not b["flagged"]], control)
    series = collect(store, api, flagged + rest, cfg.workers, log)
    kw = {"samples": cfg.bootstrap_samples, "seed": cfg.bootstrap_seed}

    by_delay = []
    for delay in DELAYS:
        groups = {True: [], False: []}
        drifts = {True: [], False: []}
        skipped = {"settled": 0, "missing": 0}
        for bet in flagged + rest:
            points = series.get(bet["bet_id"])
            if points is None:
                skipped["missing"] += 1
                continue
            price, status = price_after(points, bet["last_ts"], delay)
            if price is None:
                skipped[status] += 1
                continue
            groups[bet["flagged"]].append({**bet, "avg_price": entry_cost(price, half_spread, fee_rate)})
            # drift is reported through the same machinery: "final" = later price, "price" = entry
            drifts[bet["flagged"]].append({**bet, "final_price": price})
        by_delay.append({
            "delay_seconds": delay, "skipped": skipped,
            "follow": _versus(groups[True], groups[False], kw),
            "drift": {"flagged": group_stats(drifts[True], **kw), "not_flagged": group_stats(drifts[False], **kw),
                      "difference": difference(drifts[True], drifts[False], **kw)},
        })
    report = {
        "generated_at": int(now()), "half_spread": half_spread, "fee_rate": fee_rate,
        "flagged_bets": len(flagged), "control_bets": len(rest),
        "at_entry": _versus(flagged, rest, kw), "by_delay": by_delay,
    }
    store.set_meta("follow", report)
    return report


def _minutes(seconds: int) -> str:
    return f"{seconds // 60} min" if seconds < 3600 else f"{seconds // 3600} h"


def format_follow(rep: dict) -> str:
    head = (f"{'group':<26}{'bets':>7}{'events':>9}{'win rate':>10}{'avg price':>11}{'excess':>10}"
            f"{'95% CI':>20}{'ROI':>9}   informed share [95% CI]")
    lines = [
        f"Settled flagged bets: {rep['flagged_bets']}; control sample of not-flagged bets: {rep['control_bets']}",
        f"Follower pays the displayed price + {rep['half_spread'] * 100:.1f}c spread cushion "
        f"+ fee of {rep['fee_rate']} x price x (1 - price)",
        "",
        "AT THE ORIGINAL WALLET'S OWN PRICE (no fee; for reference)", head,
        _row("flagged", rep["at_entry"]["flagged"]), _row("not flagged", rep["at_entry"]["not_flagged"]),
        _diff_line("flagged minus not flagged", rep["at_entry"]["difference"]), "",
    ]
    for d in rep["by_delay"]:
        label = _minutes(d["delay_seconds"])
        lines += [
            f"COPIED {label.upper()} LATER  (not counted: {d['skipped']['settled']} already settled, "
            f"{d['skipped']['missing']} without a price)",
            _row("flagged", d["follow"]["flagged"]), _row("not flagged", d["follow"]["not_flagged"]),
            _diff_line("flagged minus not flagged", d["follow"]["difference"]),
            _loo_line(d["follow"]["flagged_leave_one_out"]),
        ]
        fd, nd = d["drift"]["flagged"], d["drift"]["not_flagged"]
        if fd.get("n") and nd.get("n"):
            lines.append(f"price drift since the wallet's entry: flagged {fd['mean_excess'] * 100:+.1f}c, "
                         f"not flagged {nd['mean_excess'] * 100:+.1f}c; "
                         + _diff_line("difference", d["drift"]["difference"]))
        lines.append("")
    return "\n".join(lines)
