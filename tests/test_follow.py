import json
import unittest
from urllib.parse import parse_qs, urlparse

from insider_detector.api import DataApi
from insider_detector.config import Config
from insider_detector.follow import build_follow, entry_cost, format_follow, pick_control, price_after
from insider_detector.store import Store

T0 = 1_796_000_000


def pt(offset, price, res=300):
    return {"timestamp": T0 + offset, "price": price, "resolution_seconds": res}


class PriceAfter(unittest.TestCase):
    SERIES = [pt(0, 0.20), pt(300, 0.24), pt(600, 0.26), pt(1800, 0.30), pt(7200, 0.41)]

    def test_uses_the_first_bucket_starting_after_the_delay(self):
        self.assertEqual(price_after(self.SERIES, T0, 300), (0.24, "ok"))
        self.assertEqual(price_after(self.SERIES, T0, 301), (0.26, "ok"))     # never an earlier, cheaper bucket
        self.assertEqual(price_after(self.SERIES, T0, 1800), (0.30, "ok"))
        self.assertEqual(price_after(self.SERIES, T0, 7200), (0.41, "ok"))

    def test_order_of_points_does_not_matter(self):
        self.assertEqual(price_after(list(reversed(self.SERIES)), T0, 300), (0.24, "ok"))

    def test_market_that_settled_before_the_delay_cannot_be_followed(self):
        series = [pt(0, 0.20), pt(300, 0.60), pt(900, 1.0, res=0)]
        self.assertEqual(price_after(series, T0, 300), (0.60, "ok"))
        self.assertEqual(price_after(series, T0, 600), (None, "settled"))

    def test_no_later_observation_is_missing(self):
        self.assertEqual(price_after([pt(0, 0.2)], T0, 300), (None, "missing"))
        self.assertEqual(price_after([], T0, 300), (None, "missing"))


class Cost(unittest.TestCase):
    def test_spread_cushion_then_fee_on_the_price_paid(self):
        self.assertAlmostEqual(entry_cost(0.49, 0.01, 0.05), 0.50 + 0.05 * 0.25)
        self.assertAlmostEqual(entry_cost(0.20, 0.0, 0.0), 0.20)

    def test_cost_never_reaches_a_full_dollar_before_fees(self):
        self.assertLess(entry_cost(0.995, 0.01, 0.05), 1.0)


class Control(unittest.TestCase):
    def test_sample_is_repeatable_and_bounded(self):
        bets = [{"bet_id": f"b{i}"} for i in range(100)]
        first = pick_control(bets, 10)
        self.assertEqual(first, pick_control(list(reversed(bets)), 10))
        self.assertEqual(len(first), 10)
        self.assertEqual(len(pick_control(bets, 1000)), 100)


class EndToEnd(unittest.TestCase):
    def make_bets(self):
        bets = []
        for i in range(6):   # flagged: bought at 20c, won; price runs to 50c within five minutes
            bets.append({"bet_id": f"f{i}", "token_id": f"tf{i}", "condition_id": f"cf{i}", "event_slug": f"ef{i}",
                         "last_ts": T0, "avg_price": 0.20, "final_price": 1.0, "flagged": True, "usd": 1000.0,
                         "status": "scored", "score": 80.0, "checks": []})
        for i in range(6):   # not flagged: bought at 50c, half win, price does not move
            bets.append({"bet_id": f"n{i}", "token_id": f"tn{i}", "condition_id": f"cn{i}", "event_slug": f"en{i}",
                         "last_ts": T0, "avg_price": 0.50, "final_price": float(i % 2), "flagged": False,
                         "usd": 1000.0, "status": "screened", "score": 40.0, "checks": []})
        return bets

    def test_follow_report_and_cache(self):
        store = Store(":memory:")
        bets = self.make_bets()
        store.bets = lambda resolved=None, **kw: bets
        calls = []

        def fetch(url, timeout):
            q = {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}
            calls.append(q["token_id"])
            moved = q["token_id"].startswith("tf")
            series = [pt(0, 0.20 if moved else 0.50), pt(300, 0.50), pt(1800, 0.50)]
            if moved:
                series.append(pt(3600, 1.0, res=0))      # settled within the hour
            else:
                series.append(pt(7200, 0.50))
            return 200, {}, json.dumps({"data": series, "pagination": {}}).encode()

        api = DataApi("https://data.test/v2", requests_per_second=0, fetch=fetch, sleep=lambda s: None)
        cfg = Config(bootstrap_samples=50, workers=1)
        rep = build_follow(store, cfg, api, control=100, half_spread=0.0, fee_rate=0.0, log=lambda *_: None)
        self.assertEqual((rep["flagged_bets"], rep["control_bets"]), (6, 6))
        self.assertAlmostEqual(rep["at_entry"]["flagged"]["mean_excess"], 0.80)
        five = rep["by_delay"][0]
        self.assertAlmostEqual(five["follow"]["flagged"]["mean_excess"], 0.50)      # 1.0 - 0.50: most of it gone
        self.assertAlmostEqual(five["drift"]["flagged"]["mean_excess"], 0.30)       # 0.50 - 0.20
        self.assertAlmostEqual(five["drift"]["not_flagged"]["mean_excess"], 0.0)
        two_hours = rep["by_delay"][2]
        self.assertEqual(two_hours["skipped"], {"settled": 6, "missing": 0})         # flagged markets are over
        self.assertEqual(two_hours["follow"]["flagged"]["n"], 0)
        self.assertEqual(len(calls), 12)
        build_follow(store, cfg, api, control=100, log=lambda *_: None)            # second run: all cached
        self.assertEqual(len(calls), 12)
        self.assertIn("COPIED 5 MIN LATER", format_follow(rep))
        json.dumps(store.get_meta("follow"))

    def test_fees_and_spread_reduce_the_follower_result(self):
        store = Store(":memory:")
        bets = self.make_bets()
        store.bets = lambda resolved=None, **kw: bets
        fetch = lambda url, t: (200, {}, json.dumps({"data": [pt(300, 0.50)]}).encode())
        api = DataApi("https://data.test/v2", requests_per_second=0, fetch=fetch, sleep=lambda s: None)
        rep = build_follow(store, Config(bootstrap_samples=50, workers=1), api, control=100,
                           half_spread=0.01, fee_rate=0.05, log=lambda *_: None)
        cost = 0.51 + 0.05 * 0.51 * 0.49
        self.assertAlmostEqual(rep["by_delay"][0]["follow"]["flagged"]["mean_entry_price"], cost)
        self.assertAlmostEqual(rep["by_delay"][0]["follow"]["flagged"]["mean_excess"], 1.0 - cost)


if __name__ == "__main__":
    unittest.main()
