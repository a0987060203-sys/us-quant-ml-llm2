"""Anti-leakage test: random-date truncation numerical equality across all 5 feature dimensions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.l2_features.build_features import FEATURES_FULL, build_feature_panel


def _make_synthetic_inputs(seed: int = 7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2011-01-03", "2023-12-29")
    n = len(dates)

    # Synthetic SPY
    spy_ret = rng.normal(0.0004, 0.01, size=n)
    spy_c = 120.0 * np.cumprod(1.0 + spy_ret)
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

    ohlcv_rows = []
    news_rows = []
    sec_rows = []
    llm_rows = []

    for tk_idx, tk in enumerate(["SYN1", "SYN2", "SYN3"]):
        r = rng.normal(0.0005, 0.018, size=n)
        c = (30.0 + 15.0 * tk_idx) * np.cumprod(1.0 + r)
        o = c * (1.0 + rng.normal(0.0, 0.003, size=n))
        h = np.maximum(o, c) * (1.0 + rng.uniform(0.002, 0.015, size=n))
        l = np.minimum(o, c) * (1.0 - rng.uniform(0.002, 0.015, size=n))
        v = rng.integers(500_000, 5_000_000, size=n).astype(float)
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

        # Synthetic quarterly SEC PIT filings
        q_dates = pd.bdate_range("2011-05-01", "2023-11-15", freq="90B")
        for qi, qd in enumerate(q_dates):
            sec_rows.append(
                {
                    "ticker": tk,
                    "filed_date": qd - pd.Timedelta(days=1),
                    "effective_date": qd,
                    "pit_rev_yoy": float(rng.uniform(-0.1, 0.4)),
                    "pit_rev_accel": float(rng.uniform(-0.15, 0.15)),
                    "pit_eps_yoy_std": float(rng.uniform(-1.5, 2.5)),
                }
            )

        # Synthetic raw news & LLM facts
        ev_idx = rng.choice(np.arange(80, n - 5), size=80, replace=False)
        for ei in ev_idx:
            ed = dates[ei]
            news_rows.append(
                {
                    "date_utc": f"{ed:%Y-%m-%d} 13:00:00 UTC",
                    "effective_date": ed,
                    "ticker": tk,
                    "title": f"Company beats quarterly earnings contract {ei}",
                    "snippet": "Revenue rose strongly.",
                    "source": "synthetic",
                }
            )
            if ei % 2 == 0:
                llm_rows.append(
                    {
                        "event_id": f"{tk}_{ed:%Y%m%d}",
                        "ticker": tk,
                        "effective_date": ed,
                        "catalyst_type": "earnings_beat_raise" if ei % 4 == 0 else "product_or_contract",
                        "sentiment_polarity": 1 if ei % 3 != 0 else -1,
                        "guidance_direction": "up" if ei % 3 != 0 else "down",
                        "red_flag_dilution_or_cut": bool(ei % 6 == 0),
                        "novelty_score": int((ei % 5) + 1),
                    }
                )

    return (
        pd.concat(ohlcv_rows, ignore_index=True),
        spy_df,
        pd.DataFrame(sec_rows),
        pd.DataFrame(news_rows),
        pd.DataFrame(llm_rows),
    )


def test_random_date_truncation_exact_equality() -> None:
    """Truncating all inputs at random dates across 2014-2023 must yield identical features."""
    ohlcv_df, spy_df, sec_df, raw_news_df, llm_df = _make_synthetic_inputs()

    full_panel = build_feature_panel(
        ohlcv_df=ohlcv_df,
        spy_df=spy_df,
        sec_pit_df=sec_df,
        daily_news_df=None,
        llm_facts_df=llm_df,
        cutoff_date=None,
        raw_news_df=raw_news_df,
    )

    cutoff_dates = [
        "2014-06-18",
        "2016-11-09",
        "2018-03-22",
        "2020-08-14",
        "2022-12-07",
    ]

    for cut_str in cutoff_dates:
        cut_ts = pd.Timestamp(cut_str)
        trunc_panel = build_feature_panel(
            ohlcv_df=ohlcv_df,
            spy_df=spy_df,
            sec_pit_df=sec_df,
            daily_news_df=None,
            llm_facts_df=llm_df,
            cutoff_date=cut_ts,
            raw_news_df=raw_news_df,
        )

        full_sub = full_panel[full_panel["date"] <= cut_ts].sort_values(["ticker", "date"]).reset_index(drop=True)
        trunc_sub = trunc_panel.sort_values(["ticker", "date"]).reset_index(drop=True)
        assert len(full_sub) == len(trunc_sub)
        assert (full_sub["date"] == trunc_sub["date"]).all()
        assert (full_sub["ticker"] == trunc_sub["ticker"]).all()

        for col in FEATURES_FULL:
            a = full_sub[col].to_numpy(dtype=float)
            b = trunc_sub[col].to_numpy(dtype=float)
            assert np.allclose(a, b, atol=1e-10, rtol=1e-10, equal_nan=True), (
                f"Lookahead leak detected in feature '{col}' at cutoff {cut_str}"
            )


def test_real_data_truncation_exact_equality() -> None:
    """Verify 5-date random truncation consistency on real downloaded data when cached locally."""
    import sqlite3
    import pytest
    from src.config import FNSPID_NEWS_PATH, OHLCV_PATH, SEC_PIT_PATH, SPY_PATH, SQLITE_CACHE_PATH

    if not (OHLCV_PATH.exists() and SPY_PATH.exists() and SEC_PIT_PATH.exists() and FNSPID_NEWS_PATH.exists() and SQLITE_CACHE_PATH.exists()):
        pytest.skip("Local downloaded dataset/cache absent; synthetic truncation test covers CI.")

    sample_tickers = ["AAPL", "JPM", "XOM", "JNJ", "CAT"]
    ohlcv = pd.read_parquet(OHLCV_PATH)
    ohlcv = ohlcv[ohlcv["ticker"].isin(sample_tickers)].copy()
    spy = pd.read_parquet(SPY_PATH)
    sec = pd.read_parquet(SEC_PIT_PATH)
    sec = sec[sec["ticker"].isin(sample_tickers)].copy()
    news = pd.read_parquet(FNSPID_NEWS_PATH)
    news = news[news["ticker"].isin(sample_tickers)].copy()

    conn = sqlite3.connect(SQLITE_CACHE_PATH)
    llm = pd.read_sql_query("SELECT * FROM llm_facts WHERE ticker IN ('AAPL','JPM','XOM','JNJ','CAT')", conn)
    conn.close()
    if not llm.empty:
        llm["effective_date"] = pd.to_datetime(llm["effective_date"]).dt.normalize()
        llm["red_flag_dilution_or_cut"] = llm["red_flag_dilution_or_cut"].astype(bool)

    full_panel = build_feature_panel(
        ohlcv_df=ohlcv,
        spy_df=spy,
        sec_pit_df=sec,
        daily_news_df=None,
        llm_facts_df=llm,
        cutoff_date=None,
        raw_news_df=news,
    )

    for cut_str in ["2014-05-15", "2016-10-12", "2018-08-21", "2020-11-04", "2022-09-19"]:
        cut_ts = pd.Timestamp(cut_str)
        trunc_panel = build_feature_panel(
            ohlcv_df=ohlcv,
            spy_df=spy,
            sec_pit_df=sec,
            daily_news_df=None,
            llm_facts_df=llm,
            cutoff_date=cut_ts,
            raw_news_df=news,
        )
        full_sub = full_panel[full_panel["date"] <= cut_ts].sort_values(["ticker", "date"]).reset_index(drop=True)
        trunc_sub = trunc_panel.sort_values(["ticker", "date"]).reset_index(drop=True)
        assert len(full_sub) == len(trunc_sub)
        for col in FEATURES_FULL:
            a = full_sub[col].to_numpy(dtype=float)
            b = trunc_sub[col].to_numpy(dtype=float)
            assert np.allclose(a, b, atol=1e-10, rtol=1e-10, equal_nan=True), (
                f"Real-data leak in '{col}' at {cut_str}"
            )
