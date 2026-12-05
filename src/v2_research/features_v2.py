"""V2 Unified Feature Builder: Technicals + SEC PIT + FinBERT + Cloud Gemini + Dense Student NLP."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TICKER_TO_SECTOR
from src.l1_llm.aggregate_multiscale import score_single_event_facts
from src.l2_features.build_features import build_feature_panel
from src.v2_research.nlp_sentiment import (
    DENSE_NLP_FEATURE_COLUMNS,
    aggregate_dense_news_sentiment,
    score_news_distilled_causal,
)

V2_NEW_TECH_COLUMNS: list[str] = [
    "ret_252_skip21",
    "ret_126_skip21",
    "vol_60d",
    "sharpe_126d",
    "dist_52w_high",
    "sma100",
    "sma200",
    "above_sma200",
    "neg_atr_compression",
    "neg_vol_60d",
]

V2_DUAL_EVENT_COLUMNS: list[str] = [
    "llm_sent_60d",
    "llm_strength_60d",
    "llm_red_flag_60d",
    "llm_pos_cat_60d",
    "fb_net_30d",
    "fb_net_60d",
    "fb_neg_max_30d",
    "fb_neg_max_60d",
    "dual_red_flag_30d",
    "dual_red_flag_60d",
    "dual_bullish_30d",
    "dual_bullish_60d",
    "dual_red_flag_curr",
    "dual_bullish_curr",
    "fb_net_curr",
    "fb_neg_curr",
]

V2_RANK_SOURCE_COLUMNS: list[str] = [
    "pit_rev_yoy",
    "pit_rev_accel",
    "pit_eps_yoy_std",
    "pit_pead_ret5",
    "ret_252_skip21",
    "pos_in_52w",
    "dist_52w_high",
    "neg_atr_compression",
    "neg_vol_60d",
    "lex_mean_21d",
    "lex_mean_63d",
    "lex_neg_ratio_63d",
    "lex_sent_accel",
    "dis_sent_21d",
    "dis_sent_63d",
    "dis_neg_ratio_63d",
    "dis_sent_accel",
    "llm_strength_30d",
    "llm_sent_60d",
    "fb_net_30d",
    "fb_net_60d",
    "rs_vs_spy_20d",
    "ret_60d",
    "vol_ratio_5d_60d",
    "cmf_20d",
    "obv_slope_20d",
]

V2_CS_RANK_COLUMNS: list[str] = [f"cs_rank_{c}" for c in V2_RANK_SOURCE_COLUMNS]

V2_ALL_NEW_FEATURE_COLUMNS: list[str] = (
    V2_NEW_TECH_COLUMNS
    + V2_DUAL_EVENT_COLUMNS
    + DENSE_NLP_FEATURE_COLUMNS
    + ["neg_lex_neg_ratio_63d", "neg_dis_neg_ratio_63d"]
    + V2_CS_RANK_COLUMNS
)


def _compute_dual_event_rolling(
    panel_index_df: pd.DataFrame,
    llm_facts_df: pd.DataFrame,
    finbert_df: pd.DataFrame | None,
    cutoff_date: pd.Timestamp | None,
) -> pd.DataFrame:
    base = panel_index_df[["ticker", "date"]].copy()
    base["date"] = pd.to_datetime(base["date"]).dt.normalize().astype("datetime64[ns]")
    if cutoff_date is not None:
        base = base[base["date"] <= cutoff_date].copy()

    if llm_facts_df is None or llm_facts_df.empty:
        out = base.copy()
        for c in V2_DUAL_EVENT_COLUMNS:
            out[c] = 0.0
        return out

    llm = llm_facts_df.copy()
    llm["effective_date"] = pd.to_datetime(llm["effective_date"]).dt.normalize().astype("datetime64[ns]")
    if cutoff_date is not None:
        llm = llm[llm["effective_date"] <= cutoff_date].copy()

    if "event_id" not in llm.columns:
        llm["event_id"] = llm["ticker"].astype(str) + "_" + llm["effective_date"].dt.strftime("%Y%m%d")

    scored = score_single_event_facts(llm)
    if scored.empty:
        out = base.copy()
        for c in V2_DUAL_EVENT_COLUMNS:
            out[c] = 0.0
        return out

    scored["date"] = pd.to_datetime(scored["date"]).dt.normalize().astype("datetime64[ns]")

    if finbert_df is not None and not finbert_df.empty:
        fb = finbert_df.copy()
        fb["effective_date"] = pd.to_datetime(fb["effective_date"]).dt.normalize().astype("datetime64[ns]")
        if cutoff_date is not None:
            fb = fb[fb["effective_date"] <= cutoff_date].copy()
        fb = fb.sort_values(["ticker", "effective_date", "event_id"]).drop_duplicates(
            subset=["ticker", "effective_date"], keep="last"
        )
        fb = fb.rename(columns={"effective_date": "date"})[["ticker", "date", "fb_pos", "fb_neg", "fb_net"]]
        scored = scored.merge(fb, on=["ticker", "date"], how="left")
    else:
        scored["fb_pos"] = np.nan
        scored["fb_neg"] = np.nan
        scored["fb_net"] = np.nan

    scored["llm_sent_day"] = scored["sentiment_polarity"].astype(float)
    scored["llm_pos_cat_day"] = (
        (scored["sentiment_polarity"] > 0) & (scored["is_red_flag"] == 0) & (scored["is_noise"] == 0)
    ).astype(float)
    scored["llm_neg_evt_day"] = ((scored["sentiment_polarity"] < 0) | (scored["is_red_flag"] > 0)).astype(float)
    scored["has_fb_day"] = scored["fb_net"].notna().astype(float)
    scored["fb_net_fill"] = scored["fb_net"].fillna(0.0)
    scored["fb_neg_fill"] = scored["fb_neg"].fillna(0.0)

    scored["dual_red_flag_day"] = (
        (scored["is_red_flag"] > 0)
        | ((scored["llm_neg_evt_day"] > 0) & (scored["fb_neg_fill"] >= 0.50))
        | (scored["fb_neg_fill"] >= 0.80)
    ).astype(float)
    scored["dual_bullish_day"] = (
        (scored["llm_pos_cat_day"] > 0) & (scored["fb_neg_fill"] < 0.45) & (scored["fb_net_fill"] > -0.10)
    ).astype(float)

    ev_cols = [
        "llm_sent_day",
        "event_strength",
        "is_red_flag",
        "llm_pos_cat_day",
        "fb_net_fill",
        "fb_neg_fill",
        "has_fb_day",
        "dual_red_flag_day",
        "dual_bullish_day",
    ]
    merged = base.merge(scored[["ticker", "date"] + ev_cols], on=["ticker", "date"], how="left")
    for c in ev_cols:
        merged[c] = merged[c].fillna(0.0)
    merged = merged.sort_values(["ticker", "date"]).reset_index(drop=True)

    sum_cols = [
        "llm_sent_day",
        "event_strength",
        "is_red_flag",
        "llm_pos_cat_day",
        "fb_net_fill",
        "has_fb_day",
        "dual_red_flag_day",
        "dual_bullish_day",
    ]
    frames: list[pd.DataFrame] = []
    for tk, grp in merged.groupby("ticker", sort=False):
        g = grp.sort_values("date").set_index("date")
        r30 = g[sum_cols].rolling("30D", closed="right").sum()
        r60 = g[sum_cols].rolling("60D", closed="right").sum()
        fb_neg_max30 = g["fb_neg_fill"].rolling("30D", closed="right").max()
        fb_neg_max60 = g["fb_neg_fill"].rolling("60D", closed="right").max()

        cnt30 = r30["has_fb_day"].replace(0.0, np.nan)
        cnt60 = r60["has_fb_day"].replace(0.0, np.nan)

        res = pd.DataFrame(
            {
                "ticker": tk,
                "date": g.index.to_numpy(),
                "llm_sent_60d": r60["llm_sent_day"].to_numpy(),
                "llm_strength_60d": r60["event_strength"].to_numpy(),
                "llm_red_flag_60d": r60["is_red_flag"].to_numpy(),
                "llm_pos_cat_60d": r60["llm_pos_cat_day"].to_numpy(),
                "fb_net_30d": (r30["fb_net_fill"] / cnt30).fillna(0.0).to_numpy(),
                "fb_net_60d": (r60["fb_net_fill"] / cnt60).fillna(0.0).to_numpy(),
                "fb_neg_max_30d": fb_neg_max30.to_numpy(),
                "fb_neg_max_60d": fb_neg_max60.to_numpy(),
                "dual_red_flag_30d": r30["dual_red_flag_day"].to_numpy(),
                "dual_red_flag_60d": r60["dual_red_flag_day"].to_numpy(),
                "dual_bullish_30d": r30["dual_bullish_day"].to_numpy(),
                "dual_bullish_60d": r60["dual_bullish_day"].to_numpy(),
                "dual_red_flag_curr": g["dual_red_flag_day"].to_numpy(),
                "dual_bullish_curr": g["dual_bullish_day"].to_numpy(),
                "fb_net_curr": g["fb_net_fill"].to_numpy(),
                "fb_neg_curr": g["fb_neg_fill"].to_numpy(),
            }
        )
        frames.append(res)

    return pd.concat(frames, ignore_index=True)


def build_v2_feature_panel(
    ohlcv_df: pd.DataFrame,
    spy_df: pd.DataFrame,
    sec_pit_df: pd.DataFrame,
    raw_news_df: pd.DataFrame,
    llm_facts_df: pd.DataFrame,
    finbert_df: pd.DataFrame | None = None,
    cutoff_date: pd.Timestamp | str | None = None,
    base_panel_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build complete V2 daily feature panel strictly <= cutoff_date with zero leakage."""
    cut_ts = pd.Timestamp(cutoff_date).normalize() if cutoff_date is not None else None

    if base_panel_df is not None and cut_ts is None:
        panel = base_panel_df.copy()
        panel["date"] = pd.to_datetime(panel["date"]).dt.normalize().astype("datetime64[ns]")
    else:
        panel = build_feature_panel(
            ohlcv_df=ohlcv_df,
            spy_df=spy_df,
            sec_pit_df=sec_pit_df,
            daily_news_df=None,
            llm_facts_df=llm_facts_df,
            cutoff_date=cut_ts,
            raw_news_df=raw_news_df,
        )

    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)

    # 1. Extended strictly backward price/vol features per ticker (explicit loop avoids Pandas 3.1 groupby.apply bug)
    tech_frames: list[pd.DataFrame] = []
    for _, g in panel.groupby("ticker", sort=False):
        g = g.sort_values("date").copy()
        c = g["close_adj"]
        h = g["high_adj"]
        r1 = c.pct_change()
        g["ret_252_skip21"] = (c.shift(21) / c.shift(252)) - 1.0
        g["ret_126_skip21"] = (c.shift(21) / c.shift(126)) - 1.0
        g["vol_60d"] = r1.rolling(60, min_periods=30).std() * np.sqrt(252.0)
        mean126 = r1.rolling(126, min_periods=60).mean()
        std126 = r1.rolling(126, min_periods=60).std().replace(0.0, np.nan)
        g["sharpe_126d"] = (mean126 / std126) * np.sqrt(252.0)
        g["dist_52w_high"] = (c / h.rolling(252, min_periods=120).max()) - 1.0
        g["sma100"] = c.rolling(100, min_periods=100).mean()
        g["sma200"] = c.rolling(200, min_periods=200).mean()
        g["above_sma200"] = np.where(g["sma200"].notna(), (c > g["sma200"]).astype(float), np.nan)
        g["neg_atr_compression"] = -g["atr_compression"]
        g["neg_vol_60d"] = -g["vol_60d"]
        tech_frames.append(g)
    panel = pd.concat(tech_frames, ignore_index=True)

    # 2. Dual-Model (Gemini + FinBERT) 30d/60d event windows
    dual_df = _compute_dual_event_rolling(panel[["ticker", "date"]], llm_facts_df, finbert_df, cut_ts)
    panel = panel.merge(dual_df, on=["ticker", "date"], how="left")
    for c in V2_DUAL_EVENT_COLUMNS:
        panel[c] = panel[c].fillna(0.0)

    # 3. Stage-1 Dense NLP (Lexicon + Chronologically Distilled Student across all 779k headlines)
    scored_news = score_news_distilled_causal(
        raw_news_df=raw_news_df,
        llm_facts_df=llm_facts_df,
        finbert_df=finbert_df,
        cutoff_date=cut_ts,
    )
    dense_df = aggregate_dense_news_sentiment(panel[["ticker", "date"]], scored_news, cutoff_date=cut_ts)
    panel = panel.merge(dense_df, on=["ticker", "date"], how="left")
    panel["neg_lex_neg_ratio_63d"] = -panel["lex_neg_ratio_63d"]
    panel["neg_dis_neg_ratio_63d"] = -panel["dis_neg_ratio_63d"]

    # 4. Sector mapping + Same-day Cross-Sectional Percentile Ranks (zero cross-date dependency!)
    panel["sector"] = panel["ticker"].map(TICKER_TO_SECTOR).fillna("Other")
    panel["is_tradable"] = (
        (panel["close_raw"] >= 5.0)
        & (panel["dollar_vol_med20"] >= 5_000_000.0)
        & panel["atr14"].notna()
    )
    for col in V2_RANK_SOURCE_COLUMNS:
        panel[f"cs_rank_{col}"] = panel.groupby("date")[col].rank(pct=True)

    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    return panel
