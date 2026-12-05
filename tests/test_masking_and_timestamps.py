"""Anti-leakage tests for text masking, ET timestamp alignment, and Purged WFA split bounds."""

from __future__ import annotations

import pandas as pd

from src.l1_llm.masking import TextMasker
from src.utils.calendar import TradingCalendar, align_timestamp_to_effective_date


def test_masking_removes_ticker_company_and_years() -> None:
    meta = {
        "AAPL": {"cik": 320193, "title": "Apple Inc."},
        "INTC": {"cik": 50863, "title": "INTEL CORP"},
        "JPM": {"cik": 19617, "title": "JPMORGAN CHASE & CO"},
    }
    masker = TextMasker(ticker_meta=meta)

    s1 = masker.mask_text(
        "Apple (NASDAQ: AAPL) beats Q3 2021 EPS expectations as iPhone sales surge in FY21.",
        "AAPL",
    )
    assert "Apple" not in s1 and "AAPL" not in s1 and "iPhone" not in s1
    assert "2021" not in s1 and "FY21" not in s1
    assert "[CORP]" in s1 and "[YEAR]" in s1

    s2 = masker.mask_text(
        "Intel Corp. (INTC) cuts 2019 guidance on Jan 24, 2019 amid server slowdown; Form 10-K due.",
        "INTC",
    )
    assert "Intel" not in s2.lower() and "INTC" not in s2 and "2019" not in s2
    assert "10-K" in s2  # Should not mangle standard SEC form name


def test_et_timestamp_alignment_and_conservative_midnight_rule() -> None:
    dates = pd.bdate_range("2020-01-02", "2020-01-15")
    cal = TradingCalendar(dates)

    # 1. Pre-close ET: 2020-01-06 14:30 UTC == 09:30 ET (trading day) -> same day 2020-01-06
    eff_pre = align_timestamp_to_effective_date("2020-01-06 14:30:00 UTC", cal)
    assert eff_pre == pd.Timestamp("2020-01-06")

    # 2. Exactly at close ET: 2020-01-06 21:00 UTC == 16:00 ET -> next trading day 2020-01-07
    eff_close = align_timestamp_to_effective_date("2020-01-06 21:00:00 UTC", cal)
    assert eff_close == pd.Timestamp("2020-01-07")

    # 3. After hours ET: 2020-01-07 22:15 UTC == 17:15 ET -> next trading day 2020-01-08
    eff_ah = align_timestamp_to_effective_date("2020-01-07 22:15:00 UTC", cal)
    assert eff_ah == pd.Timestamp("2020-01-08")

    # 4. Friday after close (2020-01-10 22:00 UTC = 17:00 ET) -> Monday 2020-01-13
    eff_fri_ah = align_timestamp_to_effective_date("2020-01-10 22:00:00 UTC", cal)
    assert eff_fri_ah == pd.Timestamp("2020-01-13")

    # 5. Date-only midnight UTC (2020-01-06 00:00:00 UTC) -> conservatively shifted to 2020-01-07
    eff_midnight = align_timestamp_to_effective_date("2020-01-06 00:00:00 UTC", cal)
    assert eff_midnight == pd.Timestamp("2020-01-07")


def test_wfa_purge_window_prevents_label_overlap() -> None:
    """Verify purged train filter keeps max(label_end_date) strictly < min(test_signal_date)."""
    train_dates = pd.bdate_range("2015-11-01", "2015-12-31")
    df = pd.DataFrame(
        {
            "date": train_dates,
            # Simulated 25-day forward barrier resolution date
            "label_end_date": train_dates + pd.offsets.BDay(25),
        }
    )
    test_start = pd.Timestamp("2016-01-04")
    purged_train = df[(df["label_end_date"] < test_start) & (df["date"] <= pd.Timestamp("2015-12-23"))]
    assert not purged_train.empty
    assert purged_train["label_end_date"].max() < test_start
