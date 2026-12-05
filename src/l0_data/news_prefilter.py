"""L0: News spam removal, causal Volume Z-Score, and 2010-2015 IS-calibrated event funnel."""

from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

from src.config import (
    DAILY_NEWS_STATS_PATH,
    FNSPID_NEWS_PATH,
    OHLCV_PATH,
    PROCESSED_DIR,
    TARGET_MAX_EVENTS,
    TARGET_MIN_EVENTS,
    TRIGGERED_EVENTS_PATH,
)

logger = logging.getLogger(__name__)

# Automated market-summary / options-listicle noise patterns
SPAM_TITLE_RE = re.compile(
    r"(?:"
    r"52-week highs?|52-week lows?|biggest movers|stocks moving in|"
    r"pre-market most active|most active stocks|stocks to watch|"
    r"put and call options for|interesting .* options for|"
    r"crosses above average analyst target|crosses below average analyst target|"
    r"earnings scheduled for|ex-dividend reminder|unusual options activity|"
    r"mid-day session|after-hours session|pre-market session|"
    r"relative strength alert|notable friday option|notable wednesday option|"
    r"notable thursday option|notable tuesday option|notable monday option|"
    r"shares trading higher|shares trading lower"
    r")",
    re.IGNORECASE,
)

# Balanced material catalyst + negative red-flag keywords (zero directional lookahead bias)
CATALYST_KEYWORD_RE = re.compile(
    r"\b(?:"
    r"earnings|eps|revenue|sales|guidance|outlook|forecast|beat|beats|miss|misses|"
    r"raises?|lowers?|cuts?|slashes|hikes?|upside|downside|"
    r"fda|approval|approved|phase\s*[123i]+|clinical|trial|breakthrough|"
    r"contract|award|awarded|deal|partnership|collaboration|joint venture|launch|launches|"
    r"acquisition|acquire|acquires|merger|merge|buyout|takeover|spinoff|spin-off|divest|"
    r"restructuring|layoff|layoffs|job cuts|"
    r"offering|secondary|shelf|dilution|convertible|bankruptcy|chapter 11|default|"
    r"sec investigation|subpoena|probe|fraud|recall|lawsuit|settlement|"
    r"upgrade|upgrades|downgrade|downgrades|initiates|price target|"
    r"buyback|repurchase|dividend"
    r")\b",
    re.IGNORECASE,
)


def compute_daily_news_stats(
    news_df: pd.DataFrame,
    ohlcv_df: pd.DataFrame,
    cutoff_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Compute strictly causal per-(ticker, trading_day) article counts and Volume Z-Scores.

    Note: `cutoff_date` truncates news & price rows BEFORE rolling calculations (leakage-safe).
    """
    mkt = ohlcv_df[["ticker", "date"]].copy()
    mkt["date"] = pd.to_datetime(mkt["date"]).dt.normalize().astype("datetime64[ns]")
    nws = news_df.copy()
    nws["effective_date"] = pd.to_datetime(nws["effective_date"]).dt.normalize().astype("datetime64[ns]")

    if cutoff_date is not None:
        cut = pd.Timestamp(cutoff_date).normalize()
        mkt = mkt[mkt["date"] <= cut].copy()
        nws = nws[nws["effective_date"] <= cut].copy()

    nws = nws[~nws["title"].fillna("").str.contains(SPAM_TITLE_RE)].copy()
    nws["has_kw"] = nws["title"].fillna("").str.contains(CATALYST_KEYWORD_RE) | nws["snippet"].fillna("").str.contains(CATALYST_KEYWORD_RE)

    daily_agg = (
        nws.groupby(["ticker", "effective_date"], as_index=False)
        .agg(
            news_count=("title", "count"),
            kw_count=("has_kw", "sum"),
        )
        .rename(columns={"effective_date": "date"})
    )

    panel = mkt.merge(daily_agg, on=["ticker", "date"], how="left")
    panel["news_count"] = panel["news_count"].fillna(0.0)
    panel["kw_count"] = panel["kw_count"].fillna(0.0)
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)

    grp = panel.groupby("ticker", sort=False)
    # Strictly causal shift(1) baseline over trailing 60 trading days
    shifted_cnt = grp["news_count"].shift(1)
    base_mean = shifted_cnt.groupby(panel["ticker"]).transform(lambda s: s.rolling(60, min_periods=20).mean())
    base_std = shifted_cnt.groupby(panel["ticker"]).transform(lambda s: s.rolling(60, min_periods=20).std()).clip(lower=0.5)

    panel["news_vol_zscore"] = ((panel["news_count"] - base_mean) / base_std).fillna(0.0)
    panel["news_cnt_7d"] = grp["news_count"].transform(lambda s: s.rolling(5, min_periods=1).sum())
    panel["news_cnt_30d"] = grp["news_count"].transform(lambda s: s.rolling(21, min_periods=1).sum())
    panel["news_cnt_7d_vs_30d"] = (panel["news_cnt_7d"] / 5.0) - (panel["news_cnt_30d"] / 21.0)
    return panel


def run_news_prefilter(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter FNSPID articles into 3,000-6,000 anomalous catalyst digests (zero return lookahead)."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if not force and TRIGGERED_EVENTS_PATH.exists() and DAILY_NEWS_STATS_PATH.exists():
        ev = pd.read_parquet(TRIGGERED_EVENTS_PATH)
        st = pd.read_parquet(DAILY_NEWS_STATS_PATH)
        logger.info("Loaded cached prefiltered events: %d events", len(ev))
        return ev, st

    ohlcv_df = pd.read_parquet(OHLCV_PATH)
    news_df = pd.read_parquet(FNSPID_NEWS_PATH)

    raw_total = len(news_df)
    news_clean = news_df[~news_df["title"].fillna("").str.contains(SPAM_TITLE_RE)].copy()
    news_clean["has_kw"] = (
        news_clean["title"].fillna("").str.contains(CATALYST_KEYWORD_RE)
        | news_clean["snippet"].fillna("").str.contains(CATALYST_KEYWORD_RE)
    )

    daily_stats = compute_daily_news_stats(news_df, ohlcv_df)
    # Only experiment period 2010-2023 can trigger
    exp_stats = daily_stats[
        (daily_stats["date"] >= "2010-01-01")
        & (daily_stats["date"] <= "2023-12-31")
        & (daily_stats["kw_count"] >= 1)
    ].copy()

    # Calibrate z-score threshold using ONLY 2010-2015 IS news volume distribution (zero future data or price!)
    is_stats = exp_stats[exp_stats["date"] <= "2015-12-31"]
    target_annual = 350.0  # 350/yr * 14 yrs = ~4,900 events, well inside [3000, 6000]
    best_z = 2.5
    best_min_kw = 1

    # Search threshold grid purely on 2010-2015 annual news count rate
    candidates_grid = []
    for min_kw in (1, 2, 3):
        sub_is = is_stats[is_stats["kw_count"] >= min_kw]
        for z_thr in np.arange(1.5, 12.01, 0.25):
            n_is = int((sub_is["news_vol_zscore"] >= z_thr).sum())
            rate = n_is / 6.0
            candidates_grid.append((abs(rate - target_annual), min_kw, float(z_thr), rate))
    candidates_grid.sort(key=lambda x: x[0])
    _, best_min_kw, best_z, is_rate = candidates_grid[0]

    # Check total 2010-2023 count with chosen rule; if > TARGET_MAX_EVENTS or < TARGET_MIN_EVENTS,
    # pick next IS-calibrated rule from grid (never inspecting returns/prices!)
    triggered_mask = (exp_stats["kw_count"] >= best_min_kw) & (exp_stats["news_vol_zscore"] >= best_z)
    n_total = int(triggered_mask.sum())
    if not (TARGET_MIN_EVENTS <= n_total <= TARGET_MAX_EVENTS):
        for _, min_kw, z_thr, rate in candidates_grid:
            m = (exp_stats["kw_count"] >= min_kw) & (exp_stats["news_vol_zscore"] >= z_thr)
            cnt = int(m.sum())
            if TARGET_MIN_EVENTS <= cnt <= TARGET_MAX_EVENTS:
                best_min_kw, best_z, is_rate, triggered_mask, n_total = min_kw, z_thr, rate, m, cnt
                break

    logger.info(
        "IS (2010-2015) calibrated prefilter: min_kw=%d, news_vol_zscore>=%.2f (IS rate=%.1f/yr) -> %d total events (noise cut=%.2f%%)",
        best_min_kw,
        best_z,
        is_rate,
        n_total,
        100.0 * (1.0 - n_total / max(raw_total, 1)),
    )

    trig_days = exp_stats[triggered_mask][["ticker", "date", "news_count", "kw_count", "news_vol_zscore"]].copy()
    trig_days["is_triggered_event"] = True

    # Attach flag back into daily_stats
    daily_stats = daily_stats.merge(
        trig_days[["ticker", "date", "is_triggered_event"]],
        on=["ticker", "date"],
        how="left",
    )
    daily_stats["is_triggered_event"] = daily_stats["is_triggered_event"].fillna(False).astype(bool)

    # Build consolidated Event Digests (1 row per triggered ticker-day)
    news_kw = news_clean[news_clean["has_kw"]].copy()
    news_kw["effective_date"] = pd.to_datetime(news_kw["effective_date"]).dt.normalize()
    joined = trig_days.merge(
        news_kw,
        left_on=["ticker", "date"],
        right_on=["ticker", "effective_date"],
        how="inner",
    )

    digests: list[dict] = []
    for (tk, eff_d), grp_df in joined.groupby(["ticker", "date"], sort=True):
        # Prioritize headlines with most catalyst keyword matches
        g = grp_df.copy()
        g["_kw_hits"] = g["title"].apply(lambda t: len(CATALYST_KEYWORD_RE.findall(str(t))))
        g = g.sort_values(["_kw_hits", "source"], ascending=[False, True])
        titles = g["title"].drop_duplicates().head(3).tolist()
        top_snip = str(g.iloc[0]["snippet"] or "")
        digest_raw = " | ".join(titles)
        if top_snip:
            digest_raw = f"{digest_raw} — {top_snip}"
        if len(digest_raw) > 380:
            digest_raw = digest_raw[:377].rstrip() + "..."
        event_id = f"{tk}_{eff_d:%Y%m%d}"
        digests.append(
            {
                "event_id": event_id,
                "ticker": tk,
                "effective_date": pd.Timestamp(eff_d),
                "news_count": int(g.iloc[0]["news_count"]),
                "kw_count": int(g.iloc[0]["kw_count"]),
                "news_vol_zscore": float(g.iloc[0]["news_vol_zscore"]),
                "digest_raw": digest_raw,
                "top_title": titles[0],
                "source_mix": ",".join(sorted(g["source"].unique())),
            }
        )

    events_df = pd.DataFrame(digests).sort_values(["effective_date", "ticker"]).reset_index(drop=True)
    events_df.to_parquet(TRIGGERED_EVENTS_PATH, index=False)
    daily_stats.to_parquet(DAILY_NEWS_STATS_PATH, index=False)

    by_year = events_df.groupby(events_df["effective_date"].dt.year).size()
    logger.info("Triggered event digests saved: %d total across %d tickers.", len(events_df), events_df["ticker"].nunique())
    logger.info("Triggered events by year:\n%s", by_year.to_string())
    return events_df, daily_stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_news_prefilter()
