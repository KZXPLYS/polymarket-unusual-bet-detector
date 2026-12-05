"""API client, scanner and validation, run against a fake transport (no network)."""

import json
import unittest
from urllib.parse import parse_qs, urlparse

from insider_detector.api import ApiError, DataApi
from insider_detector.backtest import (build_report, category, difference, format_report, group_stats,
                                       leave_one_out, update_resolutions)
from insider_detector.config import Config
from insider_detector.features import DAY
from insider_detector.scanner import Scanner
from insider_detector.store import Store

NOW = 1_796_400_000


def fill(wallet, token, cond, size, price, ts, tx=None, side="BUY", slug="will-x-happen"):
    return {"proxy_wallet": wallet, "side": side, "token_id": token, "condition_id": cond, "size": size,
            "price": price, "timestamp": ts, "title": f"Market {cond}", "slug": slug, "event_slug": slug,
            "outcome": "Yes", "outcome_index": 0, "name": "", "pseudonym": "Anon",
            "transaction_hash": tx or f"0x{wallet}{token}{ts}"}


class FakeBackend:
    """Answers the handful of routes the scanner uses."""

    def __init__(self):
        self.tape = []          # newest first
        self.stats = {}         # wallet -> {"join_date":..., "trades":...}
        self.history = {}       # wallet -> rows
        self.holders = {}       # condition -> groups
        self.tokens = {}        # token -> {"resolved":..., "final_price":...}
        self.fail = {}          # path -> list of statuses to return first
        self.requests = []

    def __call__(self, url, timeout):
        u = urlparse(url)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        path = u.path.replace("/v2", "")
        self.requests.append((path, q))
        if self.fail.get(path):
            status = self.fail[path].pop(0)
            return status, {"Retry-After": "0"}, b'{"error":"busy"}'
        if path == "/trades" and "user" not in q:
            size = int(q.get("limit", 1000)) if "cursor" not in q else 2
            start = int(q.get("cursor", 0))
            rows = [r for r in self.tape if r["size"] * r["price"] >= float(q["filter_amount"])]
            page = rows[start:start + size]
            nxt = start + size if start + size < len(rows) else None
            body = {"data": page, "pagination": {"has_more": nxt is not None,
                                                 "next_cursor": str(nxt) if nxt is not None else None}}
        elif path == "/trades":
            rows = [r for r in self.history.get(q["user"], []) if r["timestamp"] <= int(q["end"])]
            body = {"data": rows, "pagination": {"has_more": False, "next_cursor": None}}
        elif path == "/user-stats":
            body = {"data": self.stats.get(q["user"])}
        elif path == "/holders":
            body = {"data": self.holders.get(q["condition"], [])}
        elif path == "/tokens":
            body = {"data": [{"token_id": t, **self.tokens.get(t, {"resolved": False, "final_price": None})}
                             for t in q["token_id"].split(",")]}
        else:
            return 404, {}, b'{"error":"not found"}'
        return 200, {}, json.dumps(body).encode()


def make(backend, cfg=None):
    cfg = cfg or Config()
    api = DataApi(cfg.api_base, requests_per_second=0, fetch=backend, sleep=lambda s: None)
    store = Store(":memory:")
    logs = []
    return Scanner(cfg, api, store, now=lambda: NOW, log=logs.append), api, store, logs


def insider_like(backend, wallet="0xnew", token="t1", cond="c1", price=0.10, ts=NOW - 600):
    f = fill(wallet, token, cond, 50000, price, ts)
    backend.tape.insert(0, f)
    backend.stats[wallet] = {"join_date": ts - DAY, "trades": 1}
    backend.history[wallet] = [f]
    backend.holders[cond] = [{"token_id": token, "holders": [{"proxy_wallet": wallet, "amount": 50000}]}]
    return f


def whale_like(backend, wallet="0xwhale", token="t2", cond="c2", price=0.55, ts=NOW - 500):
    f = fill(wallet, token, cond, 40000, price, ts)
    backend.tape.insert(0, f)
    backend.stats[wallet] = {"join_date": ts - 500 * DAY, "trades": 900}
    backend.history[wallet] = [f]
    return f


class ApiClient(unittest.TestCase):
    def test_pages_follow_the_cursor_and_resend_filters(self):
        be = FakeBackend()
        be.tape = [fill("0xa", "t", "c", 10000, 0.5, NOW - i) for i in range(5)]
        api = DataApi(fetch=be, requests_per_second=0, sleep=lambda s: None)
        rows = [r for page, _ in api.pages("/trades", {"limit": 2, "filter_amount": 2000, "side": "BUY"})
                for r in page]
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(q.get("filter_amount") == "2000" and q.get("side") == "BUY"
                            for _, q in be.requests))
        self.assertEqual(sum(1 for _, q in be.requests if "cursor" in q), 2)

    def test_max_pages_stops_the_walk(self):
        be = FakeBackend()
        be.tape = [fill("0xa", "t", "c", 10000, 0.5, NOW - i) for i in range(9)]
        api = DataApi(fetch=be, requests_per_second=0, sleep=lambda s: None)
        self.assertEqual(len(list(api.pages("/trades", {"limit": 2, "filter_amount": 1}, max_pages=2))), 2)

    def test_retries_on_429_then_succeeds(self):
        be = FakeBackend()
        be.fail["/user-stats"] = [429, 503]
        be.stats["0xa"] = {"join_date": 1, "trades": 2}
        api = DataApi(fetch=be, requests_per_second=0, sleep=lambda s: None)
        self.assertEqual(api.user_stats("0xa")["trades"], 2)
        self.assertEqual(api.calls, 3)

    def test_gives_up_after_max_retries(self):
        be = FakeBackend()
        be.fail["/user-stats"] = [503] * 10
        api = DataApi(fetch=be, requests_per_second=0, sleep=lambda s: None, max_retries=2)
        with self.assertRaises(ApiError):
            api.user_stats("0xa")

    def test_client_errors_are_not_retried(self):
        api = DataApi(fetch=lambda url, t: (400, {}, b"bad"), requests_per_second=0, sleep=lambda s: None)
        with self.assertRaises(ApiError) as ctx:
            api.get("/trades")
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(api.calls, 1)


class ScannerFlow(unittest.TestCase):
    def test_flags_the_fresh_wallet_and_screens_out_the_whale(self):
        be = FakeBackend()
        insider_like(be)
        whale_like(be)
        scanner, api, store, _ = make(be)
        done = scanner.run_once()
        self.assertEqual((done["scored"], done["screened"], done["flagged"]), (1, 1, 1))
        flagged = store.bets(flagged=True)
        self.assertEqual([b["wallet"] for b in flagged], ["0xnew"])
        self.assertEqual(flagged[0]["score"], 100.0)
        whale = store.get_bet("0xwhale", "t2")
        self.assertEqual(whale["status"], "screened")
        # the whale cost one stats call and no history or holders lookups
        whale_calls = [p for p, q in be.requests if q.get("user") == "0xwhale"]
        self.assertEqual(whale_calls, ["/user-stats"])

    def test_small_bets_are_ignored(self):
        be = FakeBackend()
        be.tape = [fill("0xs", "t", "c", 2000, 0.5, NOW - 60)]   # $1,000
        scanner, _, store, _ = make(be)
        scanner.run_once()
        self.assertEqual(store.counts()["bets"], 0)

    def test_fills_add_up_to_one_bet(self):
        be = FakeBackend()
        a = fill("0xnew", "t1", "c1", 10000, 0.10, NOW - 700)    # $1,000
        b = fill("0xnew", "t1", "c1", 5000, 0.30, NOW - 600)     # $1,500
        be.tape = [b, a]
        be.stats["0xnew"] = {"join_date": NOW - DAY, "trades": 1}
        be.history["0xnew"] = [a, b]
        scanner, _, store, _ = make(be)
        scanner.run_once()
        bet = store.get_bet("0xnew", "t1")
        self.assertAlmostEqual(bet["usd"], 2500.0)
        self.assertAlmostEqual(bet["avg_price"], 2500 / 15000)
        self.assertEqual(bet["n_fills"], 2)

    def test_second_scan_does_not_rescore_or_duplicate(self):
        be = FakeBackend()
        insider_like(be)
        scanner, api, store, _ = make(be)
        scanner.run_once()
        calls = api.calls
        done = scanner.run_once()
        self.assertEqual(done["candidates"], 0)
        self.assertEqual(store.counts()["bets"], 1)
        self.assertEqual(api.calls, calls + 1)   # just the tape read

    def test_interrupted_run_is_resumed(self):
        be = FakeBackend()
        insider_like(be)
        whale_like(be)
        scanner, _, store, _ = make(be)
        scanner.ingest_live()                       # fills stored, then the run "crashes" before scoring
        self.assertEqual(store.counts()["bets"], 0)
        self.assertEqual(scanner.pending(), {("0xnew", "t1"), ("0xwhale", "t2")})
        done = scanner.run_once()                   # no new fills on the tape, backlog still gets scored
        self.assertEqual((done["candidates"], done["flagged"]), (2, 1))
        self.assertEqual(scanner.pending(), set())

    def test_new_fill_on_a_scored_bet_makes_it_pending_again(self):
        be = FakeBackend()
        first = insider_like(be)
        scanner, _, store, _ = make(be)
        scanner.run_once()
        more = fill("0xnew", "t1", "c1", 20000, 0.12, NOW - 60)
        be.tape.insert(0, more)
        be.history["0xnew"] = [first, more]
        done = scanner.run_once()
        self.assertEqual(done["candidates"], 1)
        bet = store.get_bet("0xnew", "t1")
        self.assertEqual(bet["n_fills"], 2)
        self.assertAlmostEqual(bet["usd"], 5000 + 2400)

    def test_excluded_markets_are_skipped(self):
        be = FakeBackend()
        be.tape = [fill("0xbot", "t", "c", 50000, 0.5, NOW - 60, slug="btc-updown-5m-1796399700")]
        scanner, _, store, _ = make(be)
        scanner.run_once()
        self.assertEqual(store.counts()["fills"], 0)

    def test_combo_positions_are_skipped(self):
        be = FakeBackend()
        combo = fill("0xnew", "t1", "c1", 50000, 0.10, NOW - 60)
        combo["outcome_index"] = 999
        be.tape = [combo]
        scanner, _, store, _ = make(be)
        scanner.run_once()
        self.assertEqual(store.counts()["fills"], 0)

    def test_old_bets_skip_the_holder_check_and_can_still_flag(self):
        be = FakeBackend()
        insider_like(be, ts=NOW - 3 * DAY)
        scanner, _, store, _ = make(be)
        scanner.ingest_backfill(days=5, max_pages=None)
        scanner.evaluate_many(scanner.pending(), progress_every=0)
        bet = store.get_bet("0xnew", "t1")
        holder = next(c for c in bet["checks"] if c["key"] == "top_holder")
        self.assertFalse(holder["available"])
        self.assertEqual(bet["max_available"], 85)
        self.assertTrue(bet["flagged"])
        self.assertNotIn("/holders", [p for p, _ in be.requests])

    def test_failed_history_lookup_leaves_checks_unavailable(self):
        be = FakeBackend()
        insider_like(be)
        scanner, api, store, _ = make(be)
        api.max_retries = 0
        real = be.__call__

        def flaky(url, timeout):
            if "/trades?" in url and "user=" in url:
                return 400, {}, b"nope"
            return real(url, timeout)
        api._fetch = flaky
        scanner.run_once()
        bet = store.get_bet("0xnew", "t1")
        unavailable = {c["key"] for c in bet["checks"] if not c["available"]}
        self.assertEqual(unavailable, {"thin_history", "concentration"})
        self.assertEqual(bet["max_available"], 60)


class Validation(unittest.TestCase):
    def test_resolution_updates_only_settled_tokens(self):
        be = FakeBackend()
        insider_like(be)
        insider_like(be, wallet="0xnew2", token="t3", cond="c3")
        scanner, api, store, _ = make(be)
        scanner.run_once()
        be.tokens["t1"] = {"resolved": True, "final_price": 1.0}
        self.assertEqual(update_resolutions(api, store, now=lambda: NOW),
                         {"checked": 2, "newly_resolved": 1})
        self.assertTrue(store.get_bet("0xnew", "t1")["resolved"])
        self.assertFalse(store.get_bet("0xnew2", "t3")["resolved"])
        self.assertEqual(store.unresolved_tokens(), ["t3"])

    @staticmethod
    def bet(cond, price, final, usd=1000.0):
        return {"condition_id": cond, "avg_price": price, "final_price": final, "usd": usd}

    def test_group_stats_measure_against_the_price_paid(self):
        bets = [self.bet("c1", 0.20, 1.0), self.bet("c2", 0.20, 0.0),
                self.bet("c3", 0.20, 0.0), self.bet("c4", 0.20, 0.0), self.bet("c5", 0.20, 0.0)]
        g = group_stats(bets, samples=200, seed=1)
        self.assertAlmostEqual(g["win_rate"], 0.2)
        self.assertAlmostEqual(g["mean_excess"], 0.0)     # 20% winners at a 20c price is fair
        self.assertAlmostEqual(g["roi"], 0.0)
        self.assertEqual(g["markets"], 5)
        self.assertLessEqual(g["mean_excess_ci95"][0], 0.0)
        self.assertGreaterEqual(g["mean_excess_ci95"][1], 0.0)

    def test_informed_share_is_the_sure_winner_fraction_that_explains_the_excess(self):
        # 20c bets winning half the time: 37.5% sure winners + 62.5% winning at 20% = 50%
        bets = [self.bet(f"c{i}", 0.20, 1.0 if i % 2 else 0.0) for i in range(40)]
        g = group_stats(bets, samples=300, seed=2)
        self.assertAlmostEqual(g["informed_share"], 0.375)
        self.assertLess(g["informed_share_ci95"][0], 0.375)
        self.assertGreater(g["informed_share_ci95"][1], 0.375)

    def test_fairly_priced_bets_have_no_informed_share(self):
        bets = [self.bet(f"c{i}", 0.25, 1.0 if i % 4 == 0 else 0.0) for i in range(40)]
        self.assertAlmostEqual(group_stats(bets, samples=50)["informed_share"], 0.0)

    def test_category_from_slug(self):
        self.assertEqual(category("nba-phi-atl-2026-12-04"), "sports")
        self.assertEqual(category("cfb-loutch-gas-2026-12-04-total-51pt5"), "sports")
        self.assertEqual(category("dota2-ic-tr7-2026-12-04-game2"), "sports")
        self.assertEqual(category("bitcoin-above-52k-on-december-4-2026"), "crypto")
        self.assertEqual(category("will-xrp-dip-to-0pt7-november-30-december-6-2026"), "crypto")
        self.assertEqual(category("will-no-fed-rate-cuts-happen-in-2026"), "other")
        self.assertEqual(category("will-donald-trump-be-time-person-of-the-year-2026"), "other")
        self.assertEqual(category(None), "other")

    def test_roi_is_dollar_weighted(self):
        g = group_stats([self.bet("c1", 0.5, 1.0, usd=3000), self.bet("c2", 0.5, 0.0, usd=1000)], samples=50)
        self.assertAlmostEqual(g["usd_pnl"], 2000.0)
        self.assertAlmostEqual(g["roi"], 0.5)

    def test_split_resolution_counts_at_face_value(self):
        g = group_stats([self.bet("c1", 0.30, 0.5)], samples=50)
        self.assertAlmostEqual(g["mean_excess"], 0.2)
        self.assertEqual(g["win_rate"], 0.0)
        self.assertIsNone(g["mean_excess_ci95"])            # one market: no interval

    def test_empty_group(self):
        self.assertEqual(group_stats([]), {"n": 0, "markets": 0, "events": 0})

    def test_difference_detects_a_real_gap_and_is_reproducible(self):
        good = [self.bet(f"g{i}", 0.2, 1.0 if i % 2 else 0.0) for i in range(60)]   # 50% wins at 20c
        fair = [self.bet(f"f{i}", 0.2, 1.0 if i % 5 == 0 else 0.0) for i in range(60)]
        d1 = difference(good, fair, samples=500, seed=7)
        d2 = difference(good, fair, samples=500, seed=7)
        self.assertEqual(d1, d2)
        self.assertAlmostEqual(d1["mean_excess_diff"], 0.3)
        self.assertTrue(d1["ci_excludes_zero"])

    def test_difference_needs_two_markets_per_group(self):
        self.assertIsNone(difference([self.bet("a", 0.2, 1.0)], [self.bet("b", 0.2, 0.0)]))

    def test_same_market_bets_are_one_cluster(self):
        bets = [self.bet("c1", 0.2, 1.0) for _ in range(50)] + [self.bet("c2", 0.2, 0.0)]
        g = group_stats(bets, samples=300, seed=3)
        self.assertEqual(g["events"], 2)
        # with only two markets the interval must stay wide, however many bets there are
        self.assertGreater(g["mean_excess_ci95"][1] - g["mean_excess_ci95"][0], 0.5)

    def test_markets_of_one_event_are_one_cluster(self):
        # "A wins: Yes" and "B wins: No" are two markets but one election
        bets = [dict(self.bet("a-yes", 0.6, 1.0), event_slug="mayor"),
                dict(self.bet("b-no", 0.6, 1.0), event_slug="mayor"),
                dict(self.bet("c", 0.6, 0.0), event_slug="other-thing")]
        g = group_stats(bets, samples=100, seed=1)
        self.assertEqual((g["markets"], g["events"]), (3, 2))

    def test_leave_one_out_drops_the_event_propping_the_result_up(self):
        bets = [dict(self.bet(f"m{i}", 0.6, 1.0), event_slug="mayor") for i in range(8)]       # +40c each
        bets += [dict(self.bet(f"g{i}", 0.5, 1.0 if i % 2 else 0.0), event_slug=f"game{i}") for i in range(10)]  # fair
        loo = leave_one_out(bets)
        self.assertEqual((loo["event"], loo["bets_dropped"]), ("mayor", 8))
        self.assertAlmostEqual(loo["mean_excess_without"], 0.0)
        self.assertIsNone(leave_one_out(bets[:8]))   # a single event: nothing left to compare

    def test_report_end_to_end(self):
        be = FakeBackend()
        insider_like(be)
        whale_like(be)
        scanner, api, store, _ = make(be)
        scanner.run_once()
        be.tokens["t1"] = {"resolved": True, "final_price": 1.0}
        be.tokens["t2"] = {"resolved": True, "final_price": 0.0}
        update_resolutions(api, store, now=lambda: NOW)
        rep = build_report(store, Config(bootstrap_samples=50), now=lambda: NOW)
        self.assertEqual(rep["settled_bets"], 2)
        self.assertEqual(rep["flagged"]["n"], 1)
        self.assertAlmostEqual(rep["flagged"]["mean_excess"], 0.9)
        self.assertAlmostEqual(rep["not_flagged"]["mean_excess"], -0.55)
        self.assertIsNone(rep["difference"])
        other = next(c for c in rep["by_category"] if c["category"] == "other")
        self.assertEqual((other["flagged"]["n"], other["not_flagged"]["n"]), (1, 1))
        new_wallet = next(c for c in rep["by_check"] if c["key"] == "new_wallet")
        self.assertEqual((new_wallet["earned"]["n"], new_wallet["none"]["n"]), (1, 0))   # the whale was screened
        self.assertEqual(rep["window"], {"first_bet_ts": NOW - 600, "last_bet_ts": NOW - 500})
        json.dumps(rep)   # must be serializable for the dashboard
        self.assertIn("flagged minus not flagged", format_report(rep))


if __name__ == "__main__":
    unittest.main()
