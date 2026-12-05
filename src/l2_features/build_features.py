"""L2: Unified 5-Dimension feature builder with strict point-in-time truncation safety."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.l0_data.news_prefilter import compute_daily_news_stats
from src.l1_llm.aggregate_multiscale import (
    LLM_FEATURE_COLUMNS,
    aggregate_multiscale_llm_features,
)

PRICE_FEATURES: list[str] = [
    "dist_sma20",
    "dist_sma50",
    "dist_sma200",
    "sma50_slope20",
    "pos_in_52w",
    "breakout_20d",
    "gap_ret",
    "close_in_day_range",
    "ret_5d",
    "ret_20d",
    "ret_60d",
    "rs_vs_spy_20d",
]

VOL_FEATURES: list[str] = [
    "vol_ratio_20d",
    "vol_ratio_5d_60d",
    "atr_pct",
    "atr_compression",
    "bb_width_20d",
]

FLOW_FEATURES: list[str] = [
    "obv_slope_20d",
    "cmf_20d",
    "accum_day_ratio_20d",
    "dist_day_ratio_20d",
    "net_accum_20d",
]

FUND_FEATURES: list[str] = [
    "pit_rev_yoy",
    "pit_rev_accel",
    "pit_eps_yoy_std",
    "pit_days_since_filing",
    "pit_pead_ret5",
    "pit_has_fundamental",
]

REGIME_AND_L0_NEWS_FEATURES: list[str] = [
    "spy_above_sma200",
    "spy_dist_sma50",
    "spy_ret_20d",
    "spy_vol_20d",
    "news_vol_zscore",
    "news_cnt_7d_vs_30d",
    "news_count",
    "kw_count",
]

FEATURES_NO_LLM: list[str] = (
    PRICE_FEATURES + VOL_FEATURES + FLOW_FEATURES + FUND_FEATURES + REGIME_AND_L0_NEWS_FEATURES
)
FEATURES_FULL: list[str] = FEATURES_NO_LLM + LLM_FEATURE_COLUMNS

# Round 2 stock-centric unified feature sets (retaining SPY > SMA200 binary regime, removing continuous SPY vol/ret overfitters)
REGIME_AND_L0_NEWS_R2: list[str] = [
    "spy_above_sma200",
    "news_vol_zscore",
    "news_cnt_7d_vs_30d",
]
FEATURES_NO_LLM_R2: list[str] = (
    PRICE_FEATURES + VOL_FEATURES + FLOW_FEATURES + FUND_FEATURES + REGIME_AND_L0_NEWS_R2
)
FEATURES_FULL_R2: list[str] = FEATURES_NO_LLM_R2 + LLM_FEATURE_COLUMNS


def _compute_spy_regime(spy_df: pd.DataFrame) -> pd.DataFrame:
    s = spy_df.copy()
    s["date"] = pd.to_datetime(s["date"]).dt.normalize().astype("datetime64[ns]")
    s = s.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    c = s["close_adj"]
    s["spy_close"] = c
    s["spy_sma50"] = c.rolling(50, min_periods=50).mean()
    s["spy_sma200"] = c.rolling(200, min_periods=200).mean()
    s["spy_above_sma200"] = (c > s["spy_sma200"]).astype(float)
    s.loc[s["spy_sma200"].isna(), "spy_above_sma200"] = np.nan
    s["spy_dist_sma50"] = (c / s["spy_sma50"]) - 1.0
    s["spy_ret_20d"] = c.pct_change(20)
    s["spy_vol_20d"] = c.pct_change().rolling(20, min_periods=10).std() * np.sqrt(252.0)

    # Consecutive days below SMA200 (strictly causal counter)
    below = (c < s["spy_sma200"]).fillna(False).to_numpy()
    consec = np.zeros(len(s), dtype=int)
    cnt = 0
    for i, b in enumerate(below):
        cnt = cnt + 1 if b else 0
        consec[i] = cnt
    s["spy_consec_below_sma200"] = consec
    return s[
        [
            "date",
            "spy_close",
            "spy_sma200",
            "spy_above_sma200",
            "spy_dist_sma50",
            "spy_ret_20d",
            "spy_vol_20d",
            "spy_consec_below_sma200",
        ]
    ]


def _compute_ticker_tech_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("date").reset_index(drop=True)
    o = g["open_adj"]
    h = g["high_adj"]
    l = g["low_adj"]
    c = g["close_adj"]
    v = g["volume"]
    dv = g["dollar_vol"]

    prev_c = c.shift(1)
    sma20 = c.rolling(20, min_periods=20).mean()
    sma50 = c.rolling(50, min_periods=50).mean()
    sma200 = c.rolling(200, min_periods=200).mean()
    std20 = c.rolling(20, min_periods=20).std()

    g["sma50"] = sma50
    g["dist_sma20"] = (c / sma20) - 1.0
    g["dist_sma50"] = (c / sma50) - 1.0
    g["dist_sma200"] = (c / sma200) - 1.0
    g["sma50_slope20"] = (sma50 / sma50.shift(20)) - 1.0

    high_252 = h.rolling(252, min_periods=120).max()
    low_252 = l.rolling(252, min_periods=120).min()
    g["pos_in_52w"] = (c - low_252) / (high_252 - low_252).replace(0.0, np.nan)
    g["breakout_20d"] = (c / h.rolling(20, min_periods=20).max().shift(1)) - 1.0
    g["gap_ret"] = (o / prev_c) - 1.0
    g["close_in_day_range"] = (c - l) / (h - l).replace(0.0, np.nan)
    g["ret_5d"] = c.pct_change(5)
    g["ret_20d"] = c.pct_change(20)
    g["ret_60d"] = c.pct_change(60)

    # Volume & ATR
    vol_avg20_prev = v.rolling(20, min_periods=10).mean().shift(1)
    g["vol_ratio_20d"] = v / vol_avg20_prev.replace(0.0, np.nan)
    g["vol_ratio_5d_60d"] = v.rolling(5, min_periods=3).mean() / v.rolling(60, min_periods=20).mean().replace(0.0, np.nan)
    g["dollar_vol_med20"] = dv.rolling(20, min_periods=10).median()

    tr = np.maximum(h - l, np.maximum((h - prev_c).abs(), (l - prev_c).abs()))
    atr14 = tr.rolling(14, min_periods=14).mean()
    g["atr14"] = atr14
    g["atr_pct"] = atr14 / c
    g["atr_compression"] = atr14 / atr14.rolling(60, min_periods=20).mean().replace(0.0, np.nan)
    g["bb_width_20d"] = (4.0 * std20) / sma20.replace(0.0, np.nan)

    # Flow / Chip Proxy
    direction = np.sign(c - prev_c).fillna(0.0)
    obv = (direction * v).cumsum()
    vol_sum20 = v.rolling(20, min_periods=10).sum().replace(0.0, np.nan)
    g["obv_slope_20d"] = (obv - obv.shift(20)) / vol_sum20

    mfm = ((c - l) - (h - c)) / (h - l).replace(0.0, np.nan)
    mfm = mfm.fillna(0.0)
    g["cmf_20d"] = (mfm * v).rolling(20, min_periods=10).sum() / vol_sum20

    up_vol = ((c > prev_c) & (v > vol_avg20_prev)).astype(float)
    dn_vol = ((c < prev_c) & (v > vol_avg20_prev)).astype(float)
    g["accum_day_ratio_20d"] = up_vol.rolling(20, min_periods=10).mean()
    g["dist_day_ratio_20d"] = dn_vol.rolling(20, min_periods=10).mean()
    g["net_accum_20d"] = g["accum_day_ratio_20d"] - g["dist_day_ratio_20d"]
    return g


def _attach_pit_fundamentals_for_ticker(
    tk_df: pd.DataFrame,
    sec_tk_df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach strictly causal SEC PIT fundamentals and 5-day post-filing PEAD."""
    n = len(tk_df)
    if sec_tk_df.empty:
        tk_df["pit_rev_yoy"] = np.nan
        tk_df["pit_rev_accel"] = np.nan
        tk_df["pit_eps_yoy_std"] = np.nan
        tk_df["pit_days_since_filing"] = np.nan
        tk_df["pit_pead_ret5"] = np.nan
        tk_df["pit_has_fundamental"] = 0.0
        return tk_df

    sec = sec_tk_df.sort_values("effective_date").drop_duplicates(subset=["effective_date"], keep="last").copy()
    sec["effective_date"] = pd.to_datetime(sec["effective_date"]).dt.normalize().astype("datetime64[ns]")
    sec["sec_eff_date"] = sec["effective_date"]
    tk_sorted = tk_df.sort_values("date").copy()
    tk_sorted["date"] = pd.to_datetime(tk_sorted["date"]).dt.normalize().astype("datetime64[ns]")

    merged = pd.merge_asof(
        tk_sorted,
        sec[["effective_date", "sec_eff_date", "pit_rev_yoy", "pit_rev_accel", "pit_eps_yoy_std"]].sort_values("effective_date"),
        left_on="date",
        right_on="effective_date",
        direction="backward",
    ).drop(columns=["effective_date"])

    merged["pit_has_fundamental"] = merged["sec_eff_date"].notna().astype(float)
    merged["pit_days_since_filing"] = (
        (merged["date"] - merged["sec_eff_date"]).dt.days.clip(lower=0, upper=365)
    )

    # Causal 5-trading-day PEAD: only becomes non-NaN once >=5 trading days have elapsed since sec_eff_date
    eff_arr = merged["sec_eff_date"].to_numpy()
    closes = merged["close_adj"].to_numpy(dtype=float)
    pead = np.full(n, np.nan, dtype=float)
    last_pead = np.nan
    active_start_idx: int | None = None
    anchor_close = np.nan
    prev_eff = None

    for i in range(n):
        curr_eff = eff_arr[i]
        if pd.isna(curr_eff):
            continue
        if prev_eff is None or curr_eff != prev_eff:
            prev_eff = curr_eff
            active_start_idx = i
            anchor_close = closes[i - 1] if i > 0 else closes[i]
        if active_start_idx is not None and (i - active_start_idx) == 4 and anchor_close > 0:
            last_pead = float(np.clip(closes[i] / anchor_close - 1.0, -0.5, 0.5))
        if active_start_idx is not None and (i - active_start_idx) >= 4:
            pead[i] = last_pead

    merged["pit_pead_ret5"] = pead
    return merged.drop(columns=["sec_eff_date"])


def build_feature_panel(
    ohlcv_df: pd.DataFrame,
    spy_df: pd.DataFrame,
    sec_pit_df: pd.DataFrame,
    daily_news_df: pd.DataFrame | None,
    llm_facts_df: pd.DataFrame,
    cutoff_date: pd.Timestamp | str | None = None,
    raw_news_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build complete unified 5-dimension daily feature panel strictly <= cutoff_date."""
    ohlcv = ohlcv_df.copy()
    ohlcv["date"] = pd.to_datetime(ohlcv["date"]).dt.normalize().astype("datetime64[ns]")
    spy = spy_df.copy()
    spy["date"] = pd.to_datetime(spy["date"]).dt.normalize().astype("datetime64[ns]")
    sec = sec_pit_df.copy()
    if not sec.empty:
        sec["effective_date"] = pd.to_datetime(sec["effective_date"]).dt.normalize().astype("datetime64[ns]")
    llm = llm_facts_df.copy()
    if not llm.empty:
        llm["effective_date"] = pd.to_datetime(llm["effective_date"]).dt.normalize().astype("datetime64[ns]")

    cut_ts = pd.Timestamp(cutoff_date).normalize() if cutoff_date is not None else None
    if cut_ts is not None:
        ohlcv = ohlcv[ohlcv["date"] <= cut_ts].copy()
        spy = spy[spy["date"] <= cut_ts].copy()
        if not sec.empty:
            sec = sec[sec["effective_date"] <= cut_ts].copy()
        if not llm.empty:
            llm = llm[llm["effective_date"] <= cut_ts].copy()

    if raw_news_df is not None:
        news_stats = compute_daily_news_stats(raw_news_df, ohlcv, cutoff_date=cut_ts)
        news_stats["date"] = pd.to_datetime(news_stats["date"]).dt.normalize().astype("datetime64[ns]")
        # Preserve is_triggered_event flag if daily_news_df provided it
        if daily_news_df is not None and "is_triggered_event" in daily_news_df.columns:
            dn_sub = daily_news_df[["ticker", "date", "is_triggered_event"]].copy()
            dn_sub["date"] = pd.to_datetime(dn_sub["date"]).dt.normalize().astype("datetime64[ns]")
            if cut_ts is not None:
                dn_sub = dn_sub[dn_sub["date"] <= cut_ts]
            news_stats = news_stats.merge(dn_sub, on=["ticker", "date"], how="left")
            news_stats["is_triggered_event"] = news_stats["is_triggered_event"].fillna(False).astype(bool)
        else:
            news_stats["is_triggered_event"] = False
    else:
        assert daily_news_df is not None
        news_stats = daily_news_df.copy()
        news_stats["date"] = pd.to_datetime(news_stats["date"]).dt.normalize().astype("datetime64[ns]")
        if cut_ts is not None:
            news_stats = news_stats[news_stats["date"] <= cut_ts].copy()

    # 1. Compute technicals + attach SEC PIT per ticker
    sec_by_tk = {tk: grp for tk, grp in sec.groupby("ticker")} if not sec.empty else {}
    tk_frames: list[pd.DataFrame] = []
    for tk, grp in ohlcv.groupby("ticker", sort=False):
        tech = _compute_ticker_tech_features(grp)
        sec_tk = sec_by_tk.get(tk, pd.DataFrame())
        tech = _attach_pit_fundamentals_for_ticker(tech, sec_tk)
        tk_frames.append(tech)
    panel = pd.concat(tk_frames, ignore_index=True)

    # 2. Merge SPY regime
    spy_reg = _compute_spy_regime(spy)
    panel = panel.merge(spy_reg, on="date", how="left")
    panel["rs_vs_spy_20d"] = panel["ret_20d"] - panel["spy_ret_20d"]

    # 3. Merge L0 news stats
    news_cols = ["ticker", "date", "news_count", "kw_count", "news_vol_zscore", "news_cnt_7d_vs_30d", "is_triggered_event"]
    panel = panel.merge(news_stats[news_cols], on=["ticker", "date"], how="left")
    for c in ["news_count", "kw_count", "news_vol_zscore", "news_cnt_7d_vs_30d"]:
        panel[c] = panel[c].fillna(0.0)
    panel["is_triggered_event"] = panel["is_triggered_event"].fillna(False).astype(bool)

    # 4. Merge L1 multi-scale LLM JSON features
    llm_agg = aggregate_multiscale_llm_features(panel[["ticker", "date"]], llm, cutoff_date=cut_ts)
    panel = panel.merge(llm_agg, on=["ticker", "date"], how="left")
    for c in LLM_FEATURE_COLUMNS:
        panel[c] = panel[c].fillna(0.0)

    # 5. Primary candidate mask (strictly causal at close of t)
    panel["is_primary_candidate"] = (
        panel["is_triggered_event"]
        & (panel["close_adj"] > panel["sma50"])
        & (panel["vol_ratio_20d"] >= 1.0)
        & (panel["dollar_vol_med20"] >= 5_000_000.0)
        & (panel["close_raw"] >= 5.0)
        & panel["atr14"].notna()
    )

    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    return panel
