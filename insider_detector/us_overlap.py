"""Could the checked bets also have been made on Polymarket US, and at what price?

The detector needs wallet-level data, which only the international venue
publishes. Polymarket US (the CFTC-regulated exchange open to US residents)
shows anonymous trades only. So detection happens on international data and
this module asks two follow-up questions about each settled bet:

1. Was the same event listed on Polymarket US at all?
2. For game-winner markets, where the side can be matched exactly: what did
   that side cost on Polymarket US shortly after the bet, and what is left of
   the result after the US taker fee?
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .api import ApiError, DataApi
from .backtest import _versus, category
from .config import Config
from .store import Store

GATEWAY = "https://gateway.polymarket.us"
DAY = 86400


# -- matching (pure) ---------------------------------------------------------

def slug_stem(slug: str | None) -> str:
    """Drop the id/timestamp suffixes the international venue appends to slugs."""
    return re.sub(r"(-\d{6,})+$", "", (slug or "").lower())


def slugify(title: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (title or "").lower()).strip("-")


def slim_event(event: dict) -> dict:
    markets = []
    for m in event.get("markets") or []:
        try:
            names = [str(x) for x in json.loads(m.get("outcomes") or "[]")]
            prices = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
        except (ValueError, TypeError):
            names, prices = [], []
        finals = dict(zip((n.strip().lower() for n in names), prices)) if len(names) == len(prices) else {}
        sides = [{"name": s.get("description") or "", "long": bool(s.get("long"))}
                 for s in (m.get("marketSides") or [])]
        resolved = bool(m.get("closed")) and "RESOLVED" in str(m.get("status") or "")
        markets.append({"slug": m.get("slug"), "type": m.get("marketType") or "", "sides": sides,
                        "finals": finals if resolved else {}, "fee": m.get("feeCoefficient")})
    return {"slug": (event.get("slug") or "").lower(), "title": event.get("title") or "",
            "category": event.get("category") or "", "markets": markets}


def build_index(events: list[dict]) -> dict:
    by_slug = {e["slug"]: e for e in events if e["slug"]}
    by_title: dict[str, dict | None] = {}
    for e in events:
        key = slugify(e["title"])
        if key:
            by_title[key] = None if key in by_title else e   # ambiguous titles match nothing
    return {"by_slug": by_slug, "by_title": {k: v for k, v in by_title.items() if v}}


def match_event(bet: dict, index: dict) -> tuple[dict, str] | None:
    """Same event on Polymarket US: identical slug (games), else identical title."""
    slug = (bet.get("event_slug") or "").lower()
    if slug in index["by_slug"]:
        return index["by_slug"][slug], "slug"
    stem = slug_stem(slug)
    if stem in index["by_slug"]:
        return index["by_slug"][stem], "slug"
    if stem in index["by_title"]:
        return index["by_title"][stem], "title"
    return None


def match_side(bet: dict, us_event: dict) -> dict | None:
    """The exact US contract for this bet, for game-winner markets only.

    Internationally the game-winner market carries the event's own slug and
    its outcomes are the two team names; the US moneyline lists the same names.
    """
    if (bet.get("slug") or "").lower() != (bet.get("event_slug") or "").lower():
        return None
    wanted = (bet.get("outcome") or "").strip().lower()
    if not wanted:
        return None
    for market in us_event["markets"]:
        if market["type"] != "moneyline" or len(market["sides"]) != 2:
            continue
        for side in market["sides"]:
            if side["name"].strip().lower() == wanted:
                return {"us_market": market["slug"], "long": side["long"], "fee": market["fee"],
                        "us_final": market["finals"].get(wanted)}
    return None


def price_at(history: list[dict], ts: int, long: bool, max_gap: int = 600) -> float | None:
    """Displayed buy price for one side at the first observation at or after `ts`.

    None when no observation falls within `max_gap` seconds, or the book showed
    no tradable price (0 or 1, as after settlement).
    """
    best = None
    for point in history:
        t = int(point["timestamp"])
        if ts <= t <= ts + max_gap and (best is None or t < best[0]):
            best = (t, point)
    if best is None:
        return None
    price = float(best[1]["longPrice" if long else "shortPrice"])
    return price if 0.0 < price < 1.0 else None


def fee_per_contract(price: float, theta: float) -> float:
    return theta * price * (1.0 - price)


def windows(stamps: list[int], lead: int = 300, span: int = DAY - 600) -> list[tuple[int, int]]:
    """Cover all timestamps with as few lookups as possible (each at most a day long)."""
    out = []
    for ts in sorted(stamps):
        if out and ts <= out[-1][1] - 900:
            continue
        out.append((ts - lead, ts - lead + span))
    return out


# -- network -----------------------------------------------------------------

# Crypto and finance are left out: on Polymarket US they are mostly 5-minute to hourly price
# markets, tens of thousands of them, and none correspond to the bets checked here.
US_CATEGORIES = ["sports", "politics", "culture", "macro", "climate", "technology", "geopolitics", "science"]


def fetch_us_events(api: DataApi, since_ts: int, log=print) -> list[dict]:
    """US events ending after `since_ts` (settled in the window, or still open), by category."""
    since = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(since_ts))
    events = []
    for cat in US_CATEGORIES:
        offset = 0
        while True:
            rows = api.get("/v1/events", {"limit": 500, "offset": offset, "endDateMin": since,
                                          "categories": cat}).get("events") or []
            events.extend(slim_event(e) for e in rows)
            offset += len(rows)
            if len(rows) < 500:
                break
        log(f"  US events read: {len(events)} (through {cat})")
    return events


def cached_us_events(api: DataApi, since_ts: int, path: str | None, max_age_s: int = 6 * 3600,
                     log=print, now=time.time) -> list[dict]:
    """The event list is tens of thousands of rows; keep a local copy for a few hours."""
    file = Path(path) if path else None
    if file and file.is_file():
        saved = json.loads(file.read_text(encoding="utf-8"))
        if saved["since_ts"] <= since_ts and now() - saved["fetched_at"] <= max_age_s:
            log(f"  using {len(saved['events'])} cached US events from {file}")
            return saved["events"]
    events = fetch_us_events(api, since_ts, log)
    if file:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps({"since_ts": since_ts, "fetched_at": int(now()), "events": events}),
                        encoding="utf-8")
    return events


def fetch_history(api: DataApi, market_slug: str, stamps: list[int]) -> list[dict]:
    points = []
    for start, end in windows(stamps):
        body = api.get("/v1/price-history", {"symbol": market_slug, "timestamp.startTimestamp": start,
                                             "timestamp.endTimestamp": end, "fidelity": 1})
        points.extend(body.get("history") or [])
    return points


# -- report ------------------------------------------------------------------

def build_overlap(store: Store, cfg: Config, api: DataApi | None = None, delay_s: int = 60,
                  log=print, now=time.time, cache_path: str | None = None) -> dict:
    api = api or DataApi(GATEWAY, requests_per_second=8)
    everything = store.bets(resolved=True)
    settled = [b for b in everything if category(b["slug"]) != "crypto"]   # see US_CATEGORIES
    if not settled:
        return {"settled_bets": 0}
    since = min(b["first_ts"] for b in settled) - DAY
    index = build_index(cached_us_events(api, since, cache_path, log=log, now=now))
    kw = {"samples": cfg.bootstrap_samples, "seed": cfg.bootstrap_seed}

    listed, listed_ids, how = [], set(), {"slug": 0, "title": 0}
    sided: dict[str, list] = {}
    for bet in settled:
        hit = match_event(bet, index)
        if not hit:
            continue
        us_event, kind = hit
        how[kind] += 1
        listed.append(bet)
        listed_ids.add(bet["bet_id"])
        side = match_side(bet, us_event)
        if side and side["us_final"] is not None:
            sided.setdefault(side["us_market"], []).append((bet, side))

    # Re-price the exactly matched bets at what Polymarket US showed just after each bet.
    log(f"  looking up US prices for {sum(len(v) for v in sided.values())} bets in {len(sided)} markets")
    repriced, gaps, mismatched, unpriced = [], [], 0, 0
    for market_slug, pairs in sided.items():
        try:
            history = fetch_history(api, market_slug, [b["last_ts"] + delay_s for b, _ in pairs])
        except ApiError as err:
            log(f"  price history failed for {market_slug}: {err}")
            unpriced += len(pairs)
            continue
        for bet, side in pairs:
            price = price_at(history, bet["last_ts"] + delay_s, side["long"])
            if price is None:
                unpriced += 1
                continue
            if abs(side["us_final"] - bet["final_price"]) > 0.01:
                mismatched += 1     # the two venues settled this differently; keep the US result
            theta = float(side["fee"] if side["fee"] is not None else 0.11)
            cost = price + fee_per_contract(price, theta)
            repriced.append({**bet, "avg_price": cost, "final_price": side["us_final"], "usd": bet["usd"],
                             "intl_price": bet["avg_price"], "us_price": price})
            if bet["flagged"]:
                gaps.append(price - bet["avg_price"])

    flag = lambda rows, want: [b for b in rows if bool(b["flagged"]) == want]
    intl_same = [{**b, "avg_price": b["intl_price"]} for b in repriced]
    unlisted = [b for b in settled if b["bet_id"] not in listed_ids]
    report = {
        "generated_at": int(now()),
        "delay_seconds": delay_s,
        "settled_bets": len(settled),
        "settled_flagged": len(flag(settled, True)),
        "crypto_price_bets_left_out": len(everything) - len(settled),
        "listed_on_us": {"bets": len(listed), "flagged": len(flag(listed, True)),
                         "matched_by_slug": how["slug"], "matched_by_title": how["title"]},
        "event_level": _versus(flag(listed, True), flag(listed, False), kw),
        "not_listed": _versus(flag(unlisted, True), flag(unlisted, False), kw) if unlisted else None,
        "exact_contract": {
            "bets": len(repriced), "flagged": len(flag(repriced, True)), "no_us_price": unpriced,
            "settled_differently": mismatched,
            "mean_us_minus_intl_price_flagged": sum(gaps) / len(gaps) if gaps else None,
            "at_intl_price": _versus(flag(intl_same, True), flag(intl_same, False), kw),
            "at_us_price_after_fee": _versus(flag(repriced, True), flag(repriced, False), kw),
        },
    }
    store.set_meta("us_overlap", report)
    return report


def format_overlap(rep: dict) -> str:
    from .backtest import _diff_line, _loo_line, _row
    if not rep.get("settled_bets"):
        return "No settled bets yet."
    l, x = rep["listed_on_us"], rep["exact_contract"]
    head = (f"{'group':<26}{'bets':>7}{'events':>9}{'win rate':>10}{'avg price':>11}{'excess':>10}"
            f"{'95% CI':>20}{'ROI':>9}   informed share [95% CI]")
    lines = [
        f"Settled bets: {rep['settled_bets']} ({rep['settled_flagged']} flagged); "
        f"{rep.get('crypto_price_bets_left_out', 0)} crypto-price bets left out",
        f"In events also listed on Polymarket US: {l['bets']} ({l['flagged']} flagged) "
        f"- {l['matched_by_slug']} matched by event slug, {l['matched_by_title']} by title",
        "",
        "EVENTS ALSO ON POLYMARKET US (international prices)", head,
        _row("flagged", rep["event_level"]["flagged"]), _row("not flagged", rep["event_level"]["not_flagged"]),
        _diff_line("flagged minus not flagged", rep["event_level"]["difference"]),
        _loo_line(rep["event_level"]["flagged_leave_one_out"]), "",
    ]
    if rep.get("not_listed"):
        lines += ["EVENTS NOT ON POLYMARKET US (international prices)",
                  _row("flagged", rep["not_listed"]["flagged"]), _row("not flagged", rep["not_listed"]["not_flagged"]),
                  _diff_line("flagged minus not flagged", rep["not_listed"]["difference"]),
                  _loo_line(rep["not_listed"]["flagged_leave_one_out"]), ""]
    lines += [
        f"EXACT SAME CONTRACT ON POLYMARKET US (game winners): {x['bets']} bets ({x['flagged']} flagged); "
        f"{x['no_us_price']} had no US price within 10 minutes; {x['settled_differently']} settled differently",
        "at the international entry price:",
        _row("flagged", x["at_intl_price"]["flagged"]), _row("not flagged", x["at_intl_price"]["not_flagged"]),
        _diff_line("flagged minus not flagged", x["at_intl_price"]["difference"]),
        f"at the Polymarket US price {rep['delay_seconds']}s after the bet, plus the US taker fee:",
        _row("flagged", x["at_us_price_after_fee"]["flagged"]),
        _row("not flagged", x["at_us_price_after_fee"]["not_flagged"]),
        _diff_line("flagged minus not flagged", x["at_us_price_after_fee"]["difference"]),
        _loo_line(x["at_us_price_after_fee"]["flagged_leave_one_out"]),
    ]
    gap = x["mean_us_minus_intl_price_flagged"]
    if gap is not None:
        lines.append(f"flagged bets: US price minus international entry price averaged {gap * 100:+.1f}c")
    return "\n".join(lines)
