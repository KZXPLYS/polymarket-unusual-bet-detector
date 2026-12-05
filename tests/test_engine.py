import unittest

from insider_detector.config import Config
from insider_detector.engine import OUTSIDE_TOP, score_bet, upper_bound_score

BANDS = Config().bands


def check(result, key):
    return next(c for c in result["checks"] if c["key"] == key)


class ScoreBet(unittest.TestCase):
    def test_new_single_market_top_holder_is_flagged(self):
        r = score_bet({"wallet_age_days": 1.0, "markets_traded": 1, "concentration": 1.0,
                       "avg_price": 0.10, "holder_rank": 1}, BANDS)
        self.assertEqual(r["points"], 100)
        self.assertEqual(r["score"], 100.0)
        self.assertTrue(r["flagged"])

    def test_old_wallet_with_long_history_is_not_flagged(self):
        r = score_bet({"wallet_age_days": 400, "markets_traded": 250, "concentration": 0.02,
                       "avg_price": 0.55, "holder_rank": OUTSIDE_TOP}, BANDS)
        self.assertEqual(r["points"], 0)
        self.assertFalse(r["flagged"])

    def test_band_edges(self):
        cases = [
            ("new_wallet", "wallet_age_days", [(3, 30), (3.01, 25), (7, 25), (30, 15), (30.5, 0)]),
            ("thin_history", "markets_traded", [(2, 20), (3, 14), (5, 14), (15, 6), (16, 0)]),
            ("concentration", "concentration", [(0.8, 20), (0.79, 12), (0.5, 12), (0.25, 6), (0.24, 0)]),
            ("longshot", "avg_price", [(0.15, 15), (0.16, 10), (0.30, 10), (0.45, 4), (0.46, 0)]),
            ("top_holder", "holder_rank", [(1, 15), (2, 12), (3, 12), (10, 6), (11, 0), (OUTSIDE_TOP, 0)]),
        ]
        for key, feat, pairs in cases:
            for value, expected in pairs:
                with self.subTest(check=key, value=value):
                    self.assertEqual(check(score_bet({feat: value}, BANDS), key)["points"], expected)

    def test_missing_data_is_unavailable_not_zero_or_full(self):
        r = score_bet({"wallet_age_days": 1.0, "markets_traded": 1, "concentration": 1.0,
                       "avg_price": 0.10, "holder_rank": None}, BANDS)
        holder = check(r, "top_holder")
        self.assertFalse(holder["available"])
        self.assertEqual(holder["points"], 0)
        self.assertEqual(r["max_available"], 85)   # removed from the denominator
        self.assertEqual(r["score"], 100.0)

    def test_missing_check_does_not_inflate_a_weak_bet(self):
        # 15 of 85 available points: stays far below the threshold
        r = score_bet({"wallet_age_days": 400, "markets_traded": 80, "concentration": 0.1,
                       "avg_price": 0.10, "holder_rank": None}, BANDS)
        self.assertEqual(r["points"], 15)
        self.assertFalse(r["flagged"])

    def test_too_little_evidence_never_flags(self):
        r = score_bet({"avg_price": 0.05}, BANDS)   # only 15 points checkable, all earned
        self.assertEqual(r["score"], 100.0)
        self.assertFalse(r["enough_evidence"])
        self.assertFalse(r["flagged"])

    def test_threshold_is_inclusive(self):
        # 30 + 20 + 0 + 10 + 0 = 60 of 100
        r = score_bet({"wallet_age_days": 2, "markets_traded": 2, "concentration": 0.1,
                       "avg_price": 0.25, "holder_rank": 50}, BANDS)
        self.assertEqual(r["score"], 60.0)
        self.assertTrue(r["flagged"])


class UpperBound(unittest.TestCase):
    ALL = {"wallet_age_days", "markets_traded", "concentration", "avg_price", "holder_rank"}

    def test_old_wallet_at_even_odds_cannot_reach_threshold(self):
        best = upper_bound_score({"wallet_age_days": 200, "avg_price": 0.50}, self.ALL, BANDS)
        self.assertEqual(best, 55.0)   # 0 + 20 + 20 + 0 + 15

    def test_old_wallet_at_long_odds_still_can(self):
        best = upper_bound_score({"wallet_age_days": 200, "avg_price": 0.10}, self.ALL, BANDS)
        self.assertEqual(best, 70.0)

    def test_bound_is_never_below_the_real_score(self):
        feats = {"wallet_age_days": 5, "markets_traded": 4, "concentration": 0.6,
                 "avg_price": 0.2, "holder_rank": 2}
        real = score_bet(feats, BANDS)["score"]
        best = upper_bound_score({"wallet_age_days": 5, "avg_price": 0.2}, self.ALL, BANDS)
        self.assertGreaterEqual(best, real)

    def test_uncheckable_feature_leaves_the_denominator(self):
        best = upper_bound_score({"wallet_age_days": 200, "avg_price": 0.50},
                                 self.ALL - {"holder_rank"}, BANDS)
        self.assertEqual(best, round(100 * 40 / 85, 1))


if __name__ == "__main__":
    unittest.main()
