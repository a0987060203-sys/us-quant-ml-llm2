"""Anti-leakage & execution invariants test suite for V2 Research Modules."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.l2_features.build_features import FEATURES_FULL
from src.utils.calendar import TradingCalendar
from src.v2_research.features_v2 import V2_ALL_NEW_FEATURE_COLUMNS, build_v2_feature_panel
from src.v2_research.portfolio_engine import run_event_backtest_v2, run_rebalance_backtest
from src.v2_research.strategies import (
    ML_DUAL_FULL_FEATURES,
    compute_excess_alpha_labels,
    run_purged_wfa_ranker,
)


def _make_v2_synthetic_inputs(seed: int = 19):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-04", "2023-12-29")
    n = len(dates)

    spy_ret = rng.normal(0.0004, 0.01, size=n)
    spy_c = 110.0 * np.cumprod(1.0 + spy_ret)
    spy_df = pd.DataFrame(
        {
            "date": dates,
            "ticker": "SPY",
            "open_raw": spy_c * 0.999,
            "close_raw": spy_c,
            "open_adj": spy_c * 0.999,
            "high_adj": spy_c * 1.006,
            "low_adj": spy_c * 0.994,
            "close_adj": spy_c,
            "volume": rng.integers(50_000_000, 120_000_000, size=n).astype(float),
            "dollar_vol": spy_c * 80_000_000,
        }
    )

    ohlcv_rows, news_rows, sec_rows, llm_rows, fb_rows = [], [], [], [], []
    bull_titles = [
        "Company beats quarterly EPS estimates and raises full year revenue guidance",
        "Company wins major cloud contract award and expands operating margin",
        "Company announces FDA breakthrough approval and share repurchase program",
    ]
    bear_titles = [
        "Company misses quarterly revenue view and cuts annual guidance outlook",
        "Company faces SEC probe investigation lawsuit and secondary stock offering dilution",
        "Company announces major layoffs restructuring and downgrades forecast",
    ]

    for tk_idx, tk in enumerate(["AAPL", "JPM", "XOM"]):
        r = rng.normal(0.0004, 0.018, size=n)
        c = (25.0 + 15.0 * tk_idx) * np.cumprod(1.0 + r)
        o = c * (1.0 + rng.normal(0.0, 0.003, size=n))
        h = np.maximum(o, c) * (1.0 + rng.uniform(0.002, 0.015, size=n))
        l = np.minimum(o, c) * (1.0 - rng.uniform(0.002, 0.015, size=n))
        v = rng.integers(800_000, 6_000_000, size=n).astype(float)
        ohlcv_rows.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "ticker": tk,
                    "open_raw": o,
                    "close_raw": c,
                    "open_adj": o,
                    "high_adj": h,
                    "low_adj": l,
                    "close_adj": c,
                    "volume": v,
                    "dollar_vol": c * v,
                }
            )
        )

        q_dates = pd.bdate_range("2010-05-01", "2023-11-15", freq="90B")
        for qd in q_dates:
            sec_rows.append(
                {
                    "ticker": tk,
                    "filed_date": qd - pd.Timedelta(days=1),
                    "effective_date": qd,
                    "pit_rev_yoy": float(rng.uniform(-0.1, 0.45)),
                    "pit_rev_accel": float(rng.uniform(-0.15, 0.15)),
                    "pit_eps_yoy_std": float(rng.uniform(-1.5, 2.5)),
                }
            )

        # Ensure dense news + >=100 teacher events in 2010 so Distilled Student activates in 2011+
        ev_indices = sorted(set(range(1, n - 5, 6)) | set(rng.choice(np.arange(10, n - 5), size=200, replace=False)))
        for ei in ev_indices:
            ed = dates[ei]
            is_pos = (ei + tk_idx) % 3 != 0
            title = bull_titles[ei % len(bull_titles)] if is_pos else bear_titles[ei % len(bear_titles)]
            news_rows.append(
                {
                    "date_utc": f"{ed:%Y-%m-%d} 13:00:00 UTC",
                    "effective_date": ed,
                    "ticker": tk,
                    "title": title,
                    "snippet": "Strong demand beats view." if is_pos else "Sec probe dilution risk.",
                    "source": "synthetic",
                }
            )
            if ei % 2 == 0 or ed.year == 2010:
                ev_id = f"{tk}_{ed:%Y%m%d}"
                llm_rows.append(
                    {
                        "event_id": ev_id,
                        "ticker": tk,
                        "effective_date": ed,
                        "masked_digest": f"[CORP] {title}",
                        "catalyst_type": "earnings_beat_raise" if is_pos else "ma_or_restructuring",
                        "sentiment_polarity": 1 if is_pos else -1,
                        "guidance_direction": "up" if is_pos else "down",
                        "red_flag_dilution_or_cut": bool(not is_pos),
                        "novelty_score": int((ei % 5) + 1),
                    }
                )
                fb_rows.append(
                    {
                        "event_id": ev_id,
                        "ticker": tk,
                        "effective_date": ed,
                        "fb_pos": 0.82 if is_pos else 0.05,
                        "fb_neg": 0.06 if is_pos else 0.88,
                        "fb_neu": 0.12 if is_pos else 0.07,
                        "fb_net": 0.76 if is_pos else -0.83,
                    }
                )

    return (
        pd.concat(ohlcv_rows, ignore_index=True),
        spy_df,
        pd.DataFrame(sec_rows),
        pd.DataFrame(news_rows),
        pd.DataFrame(llm_rows),
        pd.DataFrame(fb_rows),
    )


def test_v2_synthetic_truncation_exact_equality() -> None:
    """Truncating all V2 inputs at random dates must yield identical V2 & V1 features (atol=1e-10)."""
    ohlcv_df, spy_df, sec_df, raw_news_df, llm_df, fb_df = _make_v2_synthetic_inputs()

    full_panel = build_v2_feature_panel(
        ohlcv_df=ohlcv_df,
        spy_df=spy_df,
        sec_pit_df=sec_df,
        raw_news_df=raw_news_df,
        llm_facts_df=llm_df,
        finbert_df=fb_df,
        cutoff_date=None,
    )

    for cut_str in ["2014-06-18", "2016-11-09", "2018-03-22", "2020-08-14", "2022-12-07"]:
        cut_ts = pd.Timestamp(cut_str)
        trunc_panel = build_v2_feature_panel(
            ohlcv_df=ohlcv_df,
            spy_df=spy_df,
            sec_pit_df=sec_df,
            raw_news_df=raw_news_df,
            llm_facts_df=llm_df,
            finbert_df=fb_df,
            cutoff_date=cut_ts,
        )
        full_sub = full_panel[full_panel["date"] <= cut_ts].sort_values(["ticker", "date"]).reset_index(drop=True)
        trunc_sub = trunc_panel.sort_values(["ticker", "date"]).reset_index(drop=True)
        assert len(full_sub) == len(trunc_sub)
        assert (full_sub["date"] == trunc_sub["date"]).all()

        # Verify Distilled Student NLP actually activated cleanly on synthetic data
        assert trunc_sub["dis_sent_21d"].notna().sum() > 100

        for col in FEATURES_FULL + V2_ALL_NEW_FEATURE_COLUMNS:
            a = full_sub[col].to_numpy(dtype=float)
            b = trunc_sub[col].to_numpy(dtype=float)
            assert np.allclose(a, b, atol=1e-10, rtol=1e-10, equal_nan=True), (
                f"Lookahead leak detected in V2 feature '{col}' at cutoff {cut_str}"
            )


def test_v2_real_data_truncation_exact_equality() -> None:
    """Verify 5-date random truncation consistency (atol=1e-10) on real cached OHLCV/FNSPID/Gemini/FinBERT."""
    import sqlite3
    import pytest
    from src.config import FNSPID_NEWS_PATH, OHLCV_PATH, SEC_PIT_PATH, SPY_PATH, SQLITE_CACHE_PATH
    from src.v2_research.finbert_scorer import FINBERT_CACHE_PATH

    if not (
        OHLCV_PATH.exists()
        and SPY_PATH.exists()
        and SEC_PIT_PATH.exists()
        and FNSPID_NEWS_PATH.exists()
        and SQLITE_CACHE_PATH.exists()
        and FINBERT_CACHE_PATH.exists()
    ):
        pytest.skip("Local V2 cached artifacts absent.")

    sample_tickers = ["AAPL", "JPM", "XOM", "JNJ", "CAT"]
    ohlcv = pd.read_parquet(OHLCV_PATH)
    ohlcv = ohlcv[ohlcv["ticker"].isin(sample_tickers)].copy()
    spy = pd.read_parquet(SPY_PATH)
    sec = pd.read_parquet(SEC_PIT_PATH)
    sec = sec[sec["ticker"].isin(sample_tickers)].copy()
    news = pd.read_parquet(FNSPID_NEWS_PATH)
    news = news[news["ticker"].isin(sample_tickers)].copy()

    conn = sqlite3.connect(SQLITE_CACHE_PATH)
    llm = pd.read_sql_query("SELECT * FROM llm_facts", conn)
    conn.close()
    llm["effective_date"] = pd.to_datetime(llm["effective_date"]).dt.normalize()
    llm["red_flag_dilution_or_cut"] = llm["red_flag_dilution_or_cut"].astype(bool)
    fb = pd.read_parquet(FINBERT_CACHE_PATH)

    full_panel = build_v2_feature_panel(
        ohlcv_df=ohlcv,
        spy_df=spy,
        sec_pit_df=sec,
        raw_news_df=news,
        llm_facts_df=llm,
        finbert_df=fb,
        cutoff_date=None,
    )

    for cut_str in ["2014-05-15", "2016-10-12", "2018-08-21", "2020-11-04", "2022-09-19"]:
        cut_ts = pd.Timestamp(cut_str)
        trunc_panel = build_v2_feature_panel(
            ohlcv_df=ohlcv,
            spy_df=spy,
            sec_pit_df=sec,
            raw_news_df=news,
            llm_facts_df=llm,
            finbert_df=fb,
            cutoff_date=cut_ts,
        )
        full_sub = full_panel[full_panel["date"] <= cut_ts].sort_values(["ticker", "date"]).reset_index(drop=True)
        trunc_sub = trunc_panel.sort_values(["ticker", "date"]).reset_index(drop=True)
        assert len(full_sub) == len(trunc_sub)
        for col in V2_ALL_NEW_FEATURE_COLUMNS:
            a = full_sub[col].to_numpy(dtype=float)
            b = trunc_sub[col].to_numpy(dtype=float)
            assert np.allclose(a, b, atol=1e-10, rtol=1e-10, equal_nan=True), (
                f"Real-data V2 leak in '{col}' at {cut_str}"
            )


def test_v2_excess_alpha_label_purge_boundary() -> None:
    """Verify 63d excess-alpha WFA training rows strictly satisfy label_end_date < test_start."""
    ohlcv_df, spy_df, sec_df, raw_news_df, llm_df, fb_df = _make_v2_synthetic_inputs(seed=31)
    panel = build_v2_feature_panel(
        ohlcv_df=ohlcv_df,
        spy_df=spy_df,
        sec_pit_df=sec_df,
        raw_news_df=raw_news_df,
        llm_facts_df=llm_df,
        finbert_df=fb_df,
    )
    cal = TradingCalendar(spy_df["date"])
    labeled = compute_excess_alpha_labels(panel, spy_df, horizon_days=63)
    res = run_purged_wfa_ranker(
        labeled_df=labeled,
        panel_df=panel,
        cal=cal,
        feature_cols=ML_DUAL_FULL_FEATURES,
        eval_years=[2012, 2013, 2016, 2020],
        model_type="ridge",
        train_sample_step=5,
        min_train_rows=100,
        purge_trading_days=5,
    )
    for log in res["fold_logs"]:
        yr = log["eval_year"]
        anchor = pd.Timestamp(log["purge_anchor"])
        assert anchor <= pd.Timestamp(f"{yr}-01-01")
        assert pd.Timestamp(log["max_label_end"]) < anchor
    assert not res["predictions"].empty
    # Verify Dec 30 2011 pre_td exists for Day-1 January 2012 rebalance
    assert (res["predictions"]["date"] < pd.Timestamp("2012-01-01")).any()


def test_v2_rebalance_engine_no_negative_cash_gap_stop_and_lag_shift() -> None:
    """Verify rebalance engine cash conservation, gap-down stop fill, and exact signal_lag_days shifting."""
    dates = pd.bdate_range("2020-01-02", periods=245)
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

    opens = np.full(n, 100.0)
    highs = np.full(n, 101.5)
    lows = np.full(n, 99.0)
    closes = np.full(n, 100.0)
    # Day 225 gaps down sharply to 75 -> should trigger gap catastrophe stop at ~75
    opens[225] = 75.0
    highs[225] = 76.0
    lows[225] = 74.0
    closes[225] = 75.5

    panel = pd.DataFrame(
        {
            "date": dates,
            "ticker": "TST",
            "open_adj": opens,
            "high_adj": highs,
            "low_adj": lows,
            "close_adj": closes,
            "sma50": np.full(n, 95.0),
            "atr14": np.full(n, 4.0),  # 3*ATR = 12%
        }
    )
    sig_idx = 210
    rebal_targets = {dates[sig_idx]: {"TST": 1.0}}

    entries = {}
    for lag in (0, 1, 2, 3):
        res = run_rebalance_backtest(
            panel_df=panel,
            spy_df=spy_df,
            target_weights_by_signal_date=rebal_targets,
            start_date=dates[208],
            end_date=dates[-1],
            stop_loss_atr_mult=3.0,
            stop_loss_bounds=(0.10, 0.15),
            signal_lag_days=lag,
        )
        eq = res["equity_curve"]
        tr = res["trades"]
        assert (eq["cash"] >= -1e-9).all()
        assert len(tr) == 1
        assert tr.iloc[0]["reason"] == "hard_stop_gap"
        assert tr.iloc[0]["exit_price"] < 76.0
        assert res["metrics"]["total_friction_cost"] > 0.0
        entries[lag] = tr.iloc[0]["entry_date"]

    assert entries[0] == dates[sig_idx + 1]
    assert entries[1] == dates[sig_idx + 2]
    assert entries[2] == dates[sig_idx + 3]
    assert entries[3] == dates[sig_idx + 4]

    # Also test proactive Red-Flag exit shifting strictly by signal_lag_days
    opens2 = np.full(n, 100.0)
    panel2 = pd.DataFrame(
        {
            "date": dates,
            "ticker": "RFX",
            "open_adj": opens2,
            "high_adj": opens2 * 1.01,
            "low_adj": opens2 * 0.99,
            "close_adj": opens2,
            "sma50": np.full(n, 95.0),
            "atr14": np.full(n, 2.0),
        }
    )
    rf_idx = 218
    proactive = pd.DataFrame([{"ticker": "RFX", "date": dates[rf_idx], "reason": "red_flag_exit"}])
    res_lag1 = run_rebalance_backtest(
        panel_df=panel2,
        spy_df=spy_df,
        target_weights_by_signal_date={dates[210]: {"RFX": 0.9}},
        start_date=dates[208],
        end_date=dates[-1],
        proactive_exit_df=proactive,
        signal_lag_days=1,
    )
    assert len(res_lag1["trades"]) == 1
    assert res_lag1["trades"].iloc[0]["reason"] == "red_flag_exit"
    assert res_lag1["trades"].iloc[0]["exit_date"] == dates[rf_idx + 2]


def test_v2_event_engine_lag_and_spy_sweep() -> None:
    """Verify H3 event backtest engine lag shift, cash conservation, and SPY sweep accounting."""
    dates = pd.bdate_range("2020-01-02", periods=240)
    n = len(dates)
    spy_px = np.linspace(100.0, 140.0, n)
    spy_df = pd.DataFrame(
        {
            "date": dates,
            "open_adj": spy_px,
            "high_adj": spy_px * 1.005,
            "low_adj": spy_px * 0.995,
            "close_adj": spy_px,
        }
    )
    stk_px = np.linspace(50.0, 62.0, n)
    panel = pd.DataFrame(
        {
            "date": dates,
            "ticker": "EVT",
            "open_adj": stk_px,
            "high_adj": stk_px * 1.01,
            "low_adj": stk_px * 0.99,
            "close_adj": stk_px,
            "sma50": stk_px * 0.95,
            "sma100": stk_px * 0.90,
            "atr14": np.full(n, 1.5),
        }
    )
    sig_idx = 212
    sigs = pd.DataFrame([{"ticker": "EVT", "date": dates[sig_idx], "score": 0.9, "weight_mult": 1.0}])
    res0 = run_event_backtest_v2(
        panel_df=panel,
        spy_df=spy_df,
        signals_df=sigs,
        start_date=dates[208],
        end_date=dates[-1],
        use_spy_core_sweep=True,
        signal_lag_days=0,
    )
    res2 = run_event_backtest_v2(
        panel_df=panel,
        spy_df=spy_df,
        signals_df=sigs,
        start_date=dates[208],
        end_date=dates[-1],
        use_spy_core_sweep=True,
        signal_lag_days=2,
    )
    assert (res0["equity_curve"]["cash"] >= -1e-9).all()
    assert (res2["equity_curve"]["cash"] >= -1e-9).all()
    evt0 = res0["trades"][res0["trades"]["ticker"] == "EVT"]
    evt2 = res2["trades"][res2["trades"]["ticker"] == "EVT"]
    # EVT stays above SMA100, so closed trades may only have SPY fund sells; verify SPY sweep activated and paid friction
    assert res0["extra_stats"]["avg_spy_weight"] > 0.2
    assert res0["metrics"]["total_friction_cost"] > 0.0
    assert evt0.empty and evt2.empty
    # Verify non-sweep exact entry delay with red-flag exit
    rf_exit = pd.DataFrame([{"ticker": "EVT", "date": dates[220], "reason": "red_flag_exit"}])
    res_pure0 = run_event_backtest_v2(
        panel_df=panel,
        spy_df=spy_df,
        signals_df=sigs,
        start_date=dates[208],
        end_date=dates[-1],
        proactive_exit_df=rf_exit,
        use_spy_core_sweep=False,
        signal_lag_days=0,
    )
    res_pure2 = run_event_backtest_v2(
        panel_df=panel,
        spy_df=spy_df,
        signals_df=sigs,
        start_date=dates[208],
        end_date=dates[-1],
        proactive_exit_df=rf_exit,
        use_spy_core_sweep=False,
        signal_lag_days=2,
    )
    assert res_pure0["trades"].iloc[0]["entry_date"] == dates[sig_idx + 1]
    assert res_pure2["trades"].iloc[0]["entry_date"] == dates[sig_idx + 3]
    assert res_pure0["trades"].iloc[0]["exit_date"] == dates[221]
    assert res_pure2["trades"].iloc[0]["exit_date"] == dates[223]

