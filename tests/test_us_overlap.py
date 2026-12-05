import json
import unittest
from urllib.parse import parse_qs, urlparse

from insider_detector.api import DataApi
from insider_detector.config import Config
from insider_detector.store import Store
from insider_detector.us_overlap import (build_index, build_overlap, fee_per_contract, format_overlap,
                                         match_event, match_side, price_at, slim_event, slug_stem,
                                         slugify, windows)

T0 = 1_796_250_000


def us_game(slug="nba-den-phi-2026-12-02", outcomes=("Nuggets", "76ers"), finals=("0", "1"), resolved=True):
    return {"slug": slug, "title": "DEN Nuggets vs. PHI 76ers", "category": "sports", "markets": [{
        "slug": "aec-" + slug, "marketType": "moneyline", "feeCoefficient": 0.11,
        "outcomes": json.dumps(list(outcomes)), "outcomePrices": json.dumps(list(finals)),
        "closed": resolved, "status": "MARKET_STATUS_RESOLVED" if resolved else "MARKET_STATUS_OPEN",
        "marketSides": [{"description": outcomes[0], "long": True}, {"description": outcomes[1], "long": False}]}]}


def us_other(slug="usfed-dec", title="Fed Decision in December"):
    return {"slug": slug, "title": title, "category": "macro", "markets": []}


def bet(event_slug, slug=None, outcome="76ers", price=0.30, final=1.0, flagged=False, ts=T0, cond=None):
    slug = slug or event_slug
    return {"bet_id": f"w{cond or slug}{outcome}{flagged}{ts}", "event_slug": event_slug, "slug": slug,
            "outcome": outcome, "avg_price": price, "final_price": final, "flagged": flagged, "usd": 1000.0,
            "first_ts": ts, "last_ts": ts, "condition_id": cond or slug, "status": "scored", "score": 70.0,
            "checks": []}


class Matching(unittest.TestCase):
    def setUp(self):
        self.index = build_index([slim_event(us_game()), slim_event(us_other())])

    def test_slug_helpers(self):
        self.assertEqual(slug_stem("fed-decision-in-december-20260729232808632"), "fed-decision-in-december")
        self.assertEqual(slug_stem("nba-den-phi-2026-12-02"), "nba-den-phi-2026-12-02")   # dates are kept
        self.assertEqual(slugify("Fed Decision in December"), "fed-decision-in-december")

    def test_games_match_by_slug_and_others_by_title(self):
        self.assertEqual(match_event(bet("nba-den-phi-2026-12-02"), self.index)[1], "slug")
        self.assertEqual(match_event(bet("fed-decision-in-december-20260729232808632"), self.index)[1], "title")
        self.assertIsNone(match_event(bet("taipei-mayor-election-winner-20260813125857100"), self.index))

    def test_ambiguous_titles_match_nothing(self):
        index = build_index([slim_event(us_other("a")), slim_event(us_other("b"))])
        self.assertIsNone(match_event(bet("fed-decision-in-december-20260729232808632"), index))

    def test_side_is_matched_by_team_name_with_its_own_settlement(self):
        event = self.index["by_slug"]["nba-den-phi-2026-12-02"]
        winner = match_side(bet("nba-den-phi-2026-12-02", outcome="76ers"), event)
        loser = match_side(bet("nba-den-phi-2026-12-02", outcome="Nuggets"), event)
        self.assertEqual((winner["long"], winner["us_final"]), (False, 1.0))
        self.assertEqual((loser["long"], loser["us_final"]), (True, 0.0))
        self.assertEqual(winner["us_market"], "aec-nba-den-phi-2026-12-02")

    def test_spreads_and_totals_are_not_matched(self):
        event = self.index["by_slug"]["nba-den-phi-2026-12-02"]
        spread = bet("nba-den-phi-2026-12-02", slug="nba-den-phi-2026-12-02-spread-away-6pt5")
        self.assertIsNone(match_side(spread, event))
        self.assertIsNone(match_side(bet("nba-den-phi-2026-12-02", outcome="Over"), event))

    def test_unresolved_us_market_has_no_final(self):
        event = slim_event(us_game(resolved=False))
        self.assertIsNone(match_side(bet("nba-den-phi-2026-12-02"), event)["us_final"])


class Pricing(unittest.TestCase):
    HISTORY = [{"timestamp": T0 - 60, "longPrice": 0.70, "shortPrice": 0.31},
               {"timestamp": T0 + 30, "longPrice": 0.72, "shortPrice": 0.29},
               {"timestamp": T0 + 90, "longPrice": 0.75, "shortPrice": 0.26}]

    def test_first_observation_at_or_after_the_bet(self):
        self.assertEqual(price_at(self.HISTORY, T0, long=True), 0.72)     # never the earlier, cheaper quote
        self.assertEqual(price_at(self.HISTORY, T0, long=False), 0.29)
        self.assertEqual(price_at(self.HISTORY, T0 + 60, long=True), 0.75)

    def test_no_quote_nearby_is_unavailable(self):
        self.assertIsNone(price_at(self.HISTORY, T0 + 5000, long=True))
        self.assertIsNone(price_at([], T0, long=True))

    def test_settled_book_is_not_a_price(self):
        self.assertIsNone(price_at([{"timestamp": T0, "longPrice": 0, "shortPrice": 1}], T0, long=True))

    def test_fee_formula(self):
        self.assertAlmostEqual(fee_per_contract(0.50, 0.11), 0.0275)
        self.assertAlmostEqual(fee_per_contract(0.10, 0.11), 0.0099)

    def test_windows_cover_every_timestamp_within_a_day_each(self):
        stamps = [T0, T0 + 3600, T0 + 30 * 3600, T0 + 31 * 3600, T0 + 80 * 3600]
        wins = windows(stamps)
        self.assertEqual(len(wins), 3)
        for ts in stamps:
            self.assertTrue(any(a <= ts and ts + 600 <= b for a, b in wins))
        self.assertTrue(all(b - a <= 86400 for a, b in wins))


class EndToEnd(unittest.TestCase):
    def test_overlap_report(self):
        store = Store(":memory:")
        games = [f"nba-aaa-bb{i}-2026-12-02" for i in range(4)]
        bets = []
        for i, g in enumerate(games):
            bets.append(bet(g, outcome="76ers", price=0.30, final=1.0, flagged=True))    # flagged winners
            bets.append(bet(g, outcome="Nuggets", price=0.70, final=0.0, flagged=False))
        bets.append(bet("taipei-mayor-election-winner-20260813125857100", outcome="Yes", price=0.6, final=1.0,
                        flagged=True))
        bets.append(bet("some-other-thing", outcome="Yes", price=0.6, final=0.0))
        store.bets = lambda resolved=None, **kw: bets

        def fetch(url, timeout):
            u = urlparse(url)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/v1/events":
                rows = [us_game(g) for g in games] if q["offset"] == "0" and q["categories"] == "sports" else []
                return 200, {}, json.dumps({"events": rows}).encode()
            if u.path == "/v1/price-history":
                # by the time a follower looks, the US price for the 76ers has moved from 30c to 40c
                pts = [{"timestamp": T0 + 60, "longPrice": 0.61, "shortPrice": 0.40}]
                return 200, {}, json.dumps({"history": pts}).encode()
            return 404, {}, b"{}"

        api = DataApi("https://gateway.test", requests_per_second=0, fetch=fetch, sleep=lambda s: None)
        rep = build_overlap(store, Config(bootstrap_samples=50), api=api, log=lambda *_: None, now=lambda: T0)
        self.assertEqual(rep["listed_on_us"], {"bets": 8, "flagged": 4, "matched_by_slug": 8, "matched_by_title": 0})
        self.assertAlmostEqual(rep["event_level"]["flagged"]["mean_excess"], 0.70)
        self.assertEqual(rep["not_listed"]["flagged"]["n"], 1)
        exact = rep["exact_contract"]
        self.assertEqual((exact["bets"], exact["flagged"], exact["no_us_price"]), (8, 4, 0))
        self.assertAlmostEqual(exact["mean_us_minus_intl_price_flagged"], 0.10)
        # 1.0 - (0.40 + 0.11 * 0.40 * 0.60) = 0.5736
        self.assertAlmostEqual(exact["at_us_price_after_fee"]["flagged"]["mean_excess"], 0.5736)
        self.assertAlmostEqual(exact["at_intl_price"]["flagged"]["mean_excess"], 0.70)
        self.assertEqual(store.get_meta("us_overlap")["settled_bets"], 10)
        self.assertEqual(rep["crypto_price_bets_left_out"], 0)
        self.assertIn("EXACT SAME CONTRACT", format_overlap(rep))


class EventCache(unittest.TestCase):
    def test_second_run_reads_the_local_copy_until_it_is_stale(self):
        import tempfile
        from pathlib import Path
        from insider_detector.us_overlap import US_CATEGORIES, cached_us_events
        calls = []
        per_fetch = len(US_CATEGORIES)      # one request per category when every page is short

        def fetch(url, timeout):
            calls.append(url)
            return 200, {}, json.dumps({"events": [us_game()]}).encode()

        api = DataApi("https://gateway.test", requests_per_second=0, fetch=fetch, sleep=lambda s: None)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "us_events.json")
            quiet = lambda *_: None
            first = cached_us_events(api, T0, path, log=quiet, now=lambda: T0)
            again = cached_us_events(api, T0 + 3600, path, log=quiet, now=lambda: T0 + 600)
            self.assertEqual(first, again)
            self.assertEqual(len(calls), per_fetch)
            cached_us_events(api, T0 - 86400, path, log=quiet, now=lambda: T0 + 600)     # needs older events
            self.assertEqual(len(calls), 2 * per_fetch)
            cached_us_events(api, T0, path, log=quiet, now=lambda: T0 + 10 * 3600)       # copy too old
            self.assertEqual(len(calls), 3 * per_fetch)


if __name__ == "__main__":
    unittest.main()
