"""Tests for L3 asymmetric exit rules: gap-through stop, Winner-Lock weekly SMA50 trail, SPY bear switch."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.l3_backtest.engine import run_backtest


def _make_spy(dates: pd.DatetimeIndex, bull: bool = True) -> pd.DataFrame:
    # Build >200 bars so SMA200 is defined across the simulation slice
    n = len(dates)
    closes = np.linspace(100.0, 200.0, n) if bull else np.concatenate([np.full(210, 200.0), np.full(n - 210, 120.0)])
    return pd.DataFrame(
        {
            "date": dates,
            "open_adj": closes,
            "high_adj": closes * 1.005,
            "low_adj": closes * 0.995,
            "close_adj": closes,
        }
    )


def test_gap_down_stop_fills_at_open_and_cash_never_negative() -> None:
    dates = pd.bdate_range("2020-01-02", periods=230)
    spy_df = _make_spy(dates, bull=True)

    # Stock flat at 100, entry on day 211 Open=100, then gaps down to Open=80 on day 212
    n = len(dates)
    opens = np.full(n, 100.0)
    highs = np.full(n, 102.0)
    lows = np.full(n, 99.0)
    closes = np.full(n, 100.0)
    opens[212] = 80.0
    highs[212] = 82.0
    lows[212] = 79.0
    closes[212] = 81.0

    panel = pd.DataFrame(
        {
            "date": dates,
            "ticker": "TEST",
            "open_adj": opens,
            "high_adj": highs,
            "low_adj": lows,
            "close_adj": closes,
            "sma50": np.full(n, 95.0),
            "atr14": np.full(n, 4.0),  # 2 * ATR / Close = 8% -> stop around ~92
        }
    )
    signals = pd.DataFrame(
        [{"ticker": "TEST", "date": dates[210], "score": 0.8, "prob": 0.8}]
    )

    res = run_backtest(
        panel_df=panel,
        spy_df=spy_df,
        signals_df=signals,
        start_date=dates[210],
        end_date=dates[-1],
        use_ml_sizing=False,
    )
    trades = res["trades"]
    eq = res["equity_curve"]
    assert len(trades) == 1
    tr = trades.iloc[0]
    assert tr["reason"] == "hard_stop_gap"
    # Must fill at gapped Open ~ 80 * (1 - 0.001), NOT at stop price 92!
    assert tr["exit_price"] < 80.5
    assert (eq["cash"] >= -1e-9).all()


def test_winner_lock_ignores_midweek_dip_exits_on_weekly_close_below_sma50() -> None:
    # Start on a Monday so we know exact weekdays
    dates = pd.bdate_range("2020-01-06", periods=240)
    spy_df = _make_spy(dates, bull=True)
    n = len(dates)

    opens = np.full(n, 100.0)
    highs = np.full(n, 102.0)
    lows = np.full(n, 99.0)
    closes = np.full(n, 100.0)
    sma50 = np.full(n, 110.0)

    # Signal at day 210 (Mon 2020-10-26 -> entry Tue 2020-10-27 at Open=100)
    sig_idx = 210
    # Rally >= +18% at day 212 (Thu) to trigger Winner-Lock!
    opens[212] = 118.0
    highs[212] = 120.0
    lows[212] = 117.0
    closes[212] = 118.0
    sma50[212] = 110.0

    # Wait: make next week Wednesday dip below SMA50 (105 < 110), Thursday recover (113 > 110),
    # then Friday close below SMA50 (106 < 110) -> must exit only AFTER Friday weekly close!
    # 2020-01-06 is Monday: 210=Mon, 212=Wed, 217=next Wed, 218=Thu, 219=Fri, 220=Mon
    idx_wed = 217
    idx_thu = 218
    idx_fri = 219
    idx_mon = 220

    # Keep Thu/Fri of entry week above SMA50
    for k in range(213, idx_wed):
        opens[k], highs[k], lows[k], closes[k], sma50[k] = 118.0, 119.0, 117.0, 118.0, 110.0

    # Midweek Wednesday dip below SMA50 (still above breakeven stop 102)
    opens[idx_wed], highs[idx_wed], lows[idx_wed], closes[idx_wed], sma50[idx_wed] = 107.0, 108.0, 105.0, 106.0, 110.0
    # Thursday recovers above SMA50
    opens[idx_thu], highs[idx_thu], lows[idx_thu], closes[idx_thu], sma50[idx_thu] = 111.0, 114.0, 110.0, 113.0, 110.0
    # Friday closes below SMA50 -> triggers weekly close exit at Monday Open!
    opens[idx_fri], highs[idx_fri], lows[idx_fri], closes[idx_fri], sma50[idx_fri] = 108.0, 109.0, 105.0, 106.0, 110.0
    opens[idx_mon] = 105.5

    panel = pd.DataFrame(
        {
            "date": dates,
            "ticker": "WIN",
            "open_adj": opens,
            "high_adj": highs,
            "low_adj": lows,
            "close_adj": closes,
            "sma50": sma50,
            "atr14": np.full(n, 4.0),
        }
    )
    signals = pd.DataFrame([{"ticker": "WIN", "date": dates[sig_idx], "score": 0.9, "prob": 0.9}])

    res = run_backtest(
        panel_df=panel,
        spy_df=spy_df,
        signals_df=signals,
        start_date=dates[sig_idx],
        end_date=dates[-1],
        use_ml_sizing=False,
    )
    trades = res["trades"]
    assert len(trades) == 1
    tr = trades.iloc[0]
    assert tr["winner_lock"]
    assert tr["reason"] == "winner_lock_sma50_weekly"
    assert tr["exit_date"] == dates[idx_mon]
