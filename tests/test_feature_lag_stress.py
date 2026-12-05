"""Anti-leakage test: deliberate +1d / +2d / +3d feature & signal lag stress execution."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.l3_backtest.engine import run_backtest


def test_signal_lag_delays_entry_dates_correctly() -> None:
    dates = pd.bdate_range("2020-01-02", periods=240)
    n = len(dates)
    spy_df = pd.DataFrame(
        {
            "date": dates,
            "open_adj": np.linspace(100.0, 150.0, n),
            "high_adj": np.linspace(101.0, 151.0, n),
            "low_adj": np.linspace(99.0, 149.0, n),
            "close_adj": np.linspace(100.0, 150.0, n),
        }
    )
    px = np.linspace(50.0, 65.0, n)
    panel = pd.DataFrame(
        {
            "date": dates,
            "ticker": "LAG",
            "open_adj": px,
            "high_adj": px * 1.01,
            "low_adj": px * 0.99,
            "close_adj": px,
            "sma50": px * 0.95,
            "atr14": np.full(n, 1.5),
        }
    )
    sig_idx = 205
    signals = pd.DataFrame([{"ticker": "LAG", "date": dates[sig_idx], "score": 0.75, "prob": 0.75}])

    entries = {}
    for lag in (0, 1, 2, 3):
        res = run_backtest(
            panel_df=panel,
            spy_df=spy_df,
            signals_df=signals,
            start_date=dates[205],
            end_date=dates[-1],
            use_ml_sizing=True,
            p_thresh=0.50,
            signal_lag_days=lag,
        )
        tr = res["trades"]
        assert len(tr) == 1
        assert (res["equity_curve"]["cash"] >= -1e-9).all()
        entries[lag] = tr.iloc[0]["entry_date"]

    assert entries[0] == dates[sig_idx + 1]
    assert entries[1] == dates[sig_idx + 2]
    assert entries[2] == dates[sig_idx + 3]
    assert entries[3] == dates[sig_idx + 4]
