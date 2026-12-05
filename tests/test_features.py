import unittest

from insider_detector.engine import OUTSIDE_TOP
from insider_detector.features import (DAY, bet_fills_from_history, holder_rank, summarize_fills,
                                       wallet_features)

T0 = 1_796_000_000


def trade(ts, cond, token, size, price, side="BUY"):
    return {"timestamp": ts, "condition_id": cond, "token_id": token, "size": size, "price": price,
            "side": side, "proxy_wallet": "0xabc", "transaction_hash": f"0x{ts}"}


class SummarizeFills(unittest.TestCase):
    def test_several_fills_become_one_bet_with_value_weighted_price(self):
        fills = [trade(T0, "c1", "t1", 1000, 0.10), trade(T0 + 60, "c1", "t1", 3000, 0.30)]
        bet = summarize_fills(fills)
        self.assertAlmostEqual(bet["usd"], 1000.0)          # 100 + 900
        self.assertAlmostEqual(bet["shares"], 4000.0)
        self.assertAlmostEqual(bet["avg_price"], 0.25)       # not the simple mean 0.20
        self.assertEqual((bet["first_ts"], bet["last_ts"], bet["n_fills"]), (T0, T0 + 60, 2))

    def test_empty_is_none(self):
        self.assertIsNone(summarize_fills([]))

    def test_history_filter_keeps_only_buys_on_this_token_up_to_the_bet(self):
        hist = [trade(T0, "c1", "t1", 10, 0.5), trade(T0, "c1", "t1", 10, 0.5, side="SELL"),
                trade(T0, "c1", "t2", 10, 0.5), trade(T0 + 999, "c1", "t1", 10, 0.5)]
        self.assertEqual(len(bet_fills_from_history(hist, "t1", T0 + 10)), 1)


class WalletFeatures(unittest.TestCase):
    def base(self, **kw):
        args = dict(condition_id="c1", bet_first_ts=T0, eval_ts=T0 + 100, join_date=T0 - 2 * DAY,
                    history=[trade(T0, "c1", "t1", 5000, 0.2)], truncated=False, current_markets=1,
                    lookback_days=30)
        args.update(kw)
        return wallet_features(**args)

    def test_fresh_single_market_wallet(self):
        f = self.base()
        self.assertAlmostEqual(f["wallet_age_days"], 2.0)
        self.assertEqual(f["markets_traded"], 1)
        self.assertAlmostEqual(f["concentration"], 1.0)

    def test_age_is_measured_at_the_bet_not_today(self):
        f = self.base(join_date=T0 - 2 * DAY, eval_ts=T0 + 300 * DAY)
        self.assertAlmostEqual(f["wallet_age_days"], 2.0)

    def test_trades_before_join_date_make_the_wallet_older(self):
        hist = [trade(T0 - 50 * DAY, "c0", "t0", 10, 0.5), trade(T0, "c1", "t1", 5000, 0.2)]
        f = self.base(history=hist)
        self.assertAlmostEqual(f["wallet_age_days"], 50.0)

    def test_no_look_ahead(self):
        later = [trade(T0 + 5 * DAY, f"c{i}", f"t{i}", 9000, 0.5) for i in range(2, 40)]
        f = self.base(history=[trade(T0, "c1", "t1", 5000, 0.2)] + later)
        self.assertEqual(f["markets_traded"], 1)
        self.assertAlmostEqual(f["concentration"], 1.0)

    def test_concentration_counts_recent_buys_only(self):
        hist = [
            trade(T0 - 60 * DAY, "c9", "t9", 100000, 0.5),            # outside the 30-day window
            trade(T0 - 5 * DAY, "c2", "t2", 3000, 0.5),               # $1,500 elsewhere
            trade(T0 - 4 * DAY, "c2", "t2", 99999, 0.5, side="SELL"),  # sells are ignored
            trade(T0, "c1", "t1", 2500, 0.2),                          # $500 here
        ]
        f = self.base(history=hist, join_date=None)
        self.assertAlmostEqual(f["concentration"], 0.25)
        self.assertEqual(f["markets_traded"], 3)

    def test_failed_history_lookup_is_unavailable(self):
        f = self.base(history=None)
        self.assertIsNone(f["markets_traded"])
        self.assertIsNone(f["concentration"])
        self.assertAlmostEqual(f["wallet_age_days"], 2.0)   # join date still usable
        self.assertTrue(f["notes"])

    def test_truncated_history_falls_back_to_current_market_count(self):
        f = self.base(truncated=True, current_markets=420)
        self.assertEqual(f["markets_traded"], 420)

    def test_age_unavailable_without_join_date_and_with_truncated_history(self):
        f = self.base(join_date=None, truncated=True)
        self.assertIsNone(f["wallet_age_days"])


class HolderRank(unittest.TestCase):
    GROUPS = [{"token_id": "t1", "holders": [{"proxy_wallet": "0xAAA"}, {"proxy_wallet": "0xbbb"}]},
              {"token_id": "t2", "holders": [{"proxy_wallet": "0xccc"}]}]

    def test_rank_is_per_outcome_and_case_insensitive(self):
        self.assertEqual(holder_rank(self.GROUPS, "t1", "0xaaa"), 1)
        self.assertEqual(holder_rank(self.GROUPS, "t1", "0xBBB"), 2)

    def test_not_listed(self):
        self.assertEqual(holder_rank(self.GROUPS, "t1", "0xccc"), OUTSIDE_TOP)

    def test_unavailable(self):
        self.assertIsNone(holder_rank(None, "t1", "0xaaa"))
        self.assertIsNone(holder_rank(self.GROUPS, "t404", "0xaaa"))


if __name__ == "__main__":
    unittest.main()
