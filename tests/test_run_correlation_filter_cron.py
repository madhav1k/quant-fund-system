import importlib.util
import sys
import unittest
from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
spec = importlib.util.spec_from_file_location(
    "run_correlation_filter_cron", "scripts/run_correlation_filter_cron.py"
)
corr_cron = importlib.util.module_from_spec(spec)
sys.modules["run_correlation_filter_cron"] = corr_cron
spec.loader.exec_module(corr_cron)


def _trading_dates(n, start=date(2026, 3, 2)):
    days = []
    cur = start
    while len(days) < n:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    return days


class TestFetchReturnsMatrix(unittest.TestCase):
    def test_query_uses_adjusted_close_and_filters_nulls(self):
        cur = MagicMock()
        dates = _trading_dates(5)
        # psycopg2 returns NUMERIC as Decimal; verify casting + return calc.
        cur.fetchall.return_value = [
            ("AAA", dates[0], Decimal("100.00")),
            ("AAA", dates[1], Decimal("102.00")),
            ("AAA", dates[2], Decimal("101.00")),
        ]

        returns = corr_cron._fetch_returns_matrix(cur, ["AAA"], dates[-1], window_days=60)

        sql, params = cur.execute.call_args[0]
        self.assertIn("COALESCE(adj_close, close)", sql)
        self.assertIn("IS NOT NULL", sql)
        self.assertEqual(params[0], ["AAA"])
        self.assertEqual(returns["AAA"].dtype, np.float64)
        self.assertAlmostEqual(returns.loc[dates[1], "AAA"], 0.02, places=6)

    def test_split_adjusted_prices_preserve_correlation_where_raw_close_masks_it(self):
        """Regression proof: two stocks moving in lockstep (true r > 0.99)
        where one undergoes a 10:1 stock split mid-window.

        On raw `close`, the single -90% split drop collapses sample Pearson r
        near zero so both slip through Stage 4. On adjusted prices (the
        values returned by COALESCE(adj_close, close)), correlation stays
        intact and the lower-ranked stock is excluded.
        """
        rng = np.random.default_rng(42)
        dates = _trading_dates(61)
        base_rets = rng.normal(0.001, 0.015, size=60)

        # Stock A and Stock B have nearly identical daily returns (true r ~ 0.995).
        a_prices = [100.0]
        b_adj_prices = [100.0]
        b_raw_prices = [1000.0]  # pre-split 10x price
        for idx, r in enumerate(base_rets):
            a_prices.append(a_prices[-1] * (1.0 + r))
            r_b = r + rng.normal(0.0, 0.001)
            b_adj_prices.append(b_adj_prices[-1] * (1.0 + r_b))
            if idx == 30:
                # 10-for-1 stock split reflected in raw close, smooth in adj_close
                b_raw_prices.append((b_raw_prices[-1] / 10.0) * (1.0 + r_b))
            else:
                b_raw_prices.append(b_raw_prices[-1] * (1.0 + r_b))

        raw_rows = (
            [("A", d, p) for d, p in zip(dates, a_prices)]
            + [("B", d, p) for d, p in zip(dates, b_raw_prices)]
        )
        adj_rows = (
            [("A", d, p) for d, p in zip(dates, a_prices)]
            + [("B", d, p) for d, p in zip(dates, b_adj_prices)]
        )

        raw_returns = corr_cron._build_returns_matrix(raw_rows, window_days=60)
        adj_returns = corr_cron._build_returns_matrix(adj_rows, window_days=60)

        # Verify the defect on raw close: r collapses well below 0.85.
        self.assertLess(abs(raw_returns["A"].corr(raw_returns["B"])), 0.30)
        # On adjusted prices, correlation stays > 0.95 and Stage 4 excludes B.
        self.assertGreater(abs(adj_returns["A"].corr(adj_returns["B"])), 0.95)

        results, _ = corr_cron.filter_candidates(
            candidates=[("A", 0.90), ("B", 0.85)],
            held_tickers=[],
            sectors={"A": "Tech", "B": "Industrial"},
            returns=adj_returns,
        )
        by_ticker = {r[0]: r for r in results}
        self.assertEqual(by_ticker["A"][4], 1)
        self.assertTrue(by_ticker["B"][1])  # correlation_flag
        self.assertIsNone(by_ticker["B"][4])  # excluded

    def test_non_positive_prices_do_not_produce_inf_returns(self):
        dates = _trading_dates(4)
        rows = [
            ("AAA", dates[0], 100.0),
            ("AAA", dates[1], 0.0),
            ("AAA", dates[2], 105.0),
            ("AAA", dates[3], 106.0),
        ]
        returns = corr_cron._build_returns_matrix(rows, window_days=60)
        self.assertFalse(np.isinf(returns["AAA"].dropna()).any())


class TestFilterCandidates(unittest.TestCase):
    def test_sparse_two_day_overlap_does_not_falsely_reject_candidate(self):
        """Regression test for pandas corr() default min_periods=1:
        A newly-listed accepted peer with only 2 return observations always
        yields |r| = 1.0 against any candidate on those 2 days. Enforcing
        min_periods = MIN_CORRELATION_HISTORY_DAYS - 1 prevents spurious
        exclusions."""
        rng = np.random.default_rng(7)
        dates = _trading_dates(40)
        # Candidate FULL has 40 valid return days; higher-ranked SPARSE has only 2.
        returns = pd.DataFrame(
            {
                "SPARSE": [np.nan] * 38 + [0.01, -0.02],
                "FULL": rng.normal(0.0, 0.02, size=40),
            },
            index=dates,
        )
        # Sanity check: naive corr() with min_periods=1 really would return |r| == 1.0.
        self.assertAlmostEqual(abs(returns.corr().loc["FULL", "SPARSE"]), 1.0, places=6)

        results, notes = corr_cron.filter_candidates(
            candidates=[("SPARSE", 0.95), ("FULL", 0.90)],
            held_tickers=[],
            sectors={"SPARSE": "Tech", "FULL": "Healthcare"},
            returns=returns,
            min_correlation_history_days=30,
        )
        by_ticker = {r[0]: r for r in results}
        self.assertEqual(by_ticker["SPARSE"][4], 1)
        self.assertEqual(by_ticker["FULL"][4], 2)
        self.assertFalse(by_ticker["FULL"][1])
        self.assertTrue(any("SPARSE: insufficient price history" in n for n in notes))

    def test_already_held_ticker_excluded_without_double_counting_sector(self):
        """An already-held long position appearing in Stage 3's shortlist must
        be excluded cleanly even when it has insufficient price history, and
        must not consume a second sector slot."""
        returns = pd.DataFrame()  # no history at all (worst case)
        results, notes = corr_cron.filter_candidates(
            candidates=[("HELD1", 0.95), ("NEW_TECH", 0.90)],
            held_tickers=["HELD1"],
            sectors={"HELD1": "Tech", "NEW_TECH": "Tech"},
            returns=returns,
            max_names_per_sector=2,
        )
        by_ticker = {r[0]: r for r in results}
        # HELD1 excluded explicitly as already_held, not silently passed.
        self.assertTrue(by_ticker["HELD1"][1])
        self.assertEqual(by_ticker["HELD1"][3], "already_held (HELD1)")
        self.assertIsNone(by_ticker["HELD1"][4])
        # Sector count stayed at 1 (HELD1), so NEW_TECH fits under cap=2!
        self.assertEqual(by_ticker["NEW_TECH"][4], 1)
        self.assertFalse(by_ticker["NEW_TECH"][2])

    def test_held_positions_count_toward_sector_cap_and_correlation(self):
        rng = np.random.default_rng(123)
        dates = _trading_dates(40)
        base = rng.normal(0.0, 0.02, size=40)
        indep1 = rng.normal(0.0, 0.02, size=40)
        indep2 = rng.normal(0.0, 0.02, size=40)

        returns = pd.DataFrame(
            {
                "HELD_A": base,
                "CLONE_OF_HELD": base + rng.normal(0.0, 0.001, size=40),
                "TECH_OK": indep1,
                "TECH_OVER_CAP": indep2,
            },
            index=dates,
        )
        results, _ = corr_cron.filter_candidates(
            candidates=[
                ("CLONE_OF_HELD", 0.95),
                ("TECH_OK", 0.90),
                ("TECH_OVER_CAP", 0.85),
            ],
            held_tickers=["HELD_A"],
            sectors={
                "HELD_A": "Tech",
                "CLONE_OF_HELD": "Energy",
                "TECH_OK": "Tech",
                "TECH_OVER_CAP": "Tech",
            },
            returns=returns,
            max_names_per_sector=2,
        )
        by_ticker = {r[0]: r for r in results}
        # CLONE_OF_HELD rejected due to correlation with held position HELD_A.
        self.assertTrue(by_ticker["CLONE_OF_HELD"][1])
        self.assertIn("HELD_A", by_ticker["CLONE_OF_HELD"][3])
        self.assertIsNone(by_ticker["CLONE_OF_HELD"][4])
        # TECH_OK accepted (2nd Tech name, including HELD_A).
        self.assertEqual(by_ticker["TECH_OK"][4], 1)
        # TECH_OVER_CAP rejected by sector cap (would be 3 > 2).
        self.assertTrue(by_ticker["TECH_OVER_CAP"][2])
        self.assertIsNone(by_ticker["TECH_OVER_CAP"][4])

    def test_greedy_rank_order_keeps_higher_ranked_correlated_name(self):
        rng = np.random.default_rng(99)
        dates = _trading_dates(40)
        base = rng.normal(0.0, 0.015, size=40)
        returns = pd.DataFrame(
            {
                "FIRST": base,
                "SECOND": base * 1.01 + rng.normal(0.0, 0.0005, size=40),
                "THIRD": rng.normal(0.0, 0.015, size=40),
            },
            index=dates,
        )
        results, _ = corr_cron.filter_candidates(
            candidates=[("FIRST", 0.92), ("SECOND", 0.88), ("THIRD", 0.80)],
            held_tickers=[],
            sectors={"FIRST": "Tech", "SECOND": "Health", "THIRD": "Energy"},
            returns=returns,
        )
        by_ticker = {r[0]: r for r in results}
        self.assertEqual(by_ticker["FIRST"][4], 1)
        self.assertIsNone(by_ticker["SECOND"][4])
        self.assertTrue(by_ticker["SECOND"][1])
        self.assertEqual(by_ticker["THIRD"][4], 2)


if __name__ == "__main__":
    unittest.main()
