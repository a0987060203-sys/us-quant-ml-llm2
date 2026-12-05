"""L0: Download daily OHLCV market data for the universe and SPY via Yahoo Finance v8 chart API."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import logging
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from src.config import (
    BENCHMARK_TICKER,
    MARKET_END_DATE,
    MARKET_START_DATE,
    OHLCV_PATH,
    RAW_DIR,
    SPY_PATH,
    UNIVERSE_TICKERS,
)

logger = logging.getLogger(__name__)
ET_TZ = ZoneInfo("America/New_York")

CHART_URLS = [
    "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}",
    "https://query2.finance.yahoo.com/v8/finance/chart/{ticker}",
]


def _to_unix(date_str: str) -> int:
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def _download_single_chart(
    ticker: str,
    period1: int,
    period2: int,
    max_retries: int = 4,
) -> pd.DataFrame | None:
    session = requests.Session()
    headers = {"User-Agent": "Mozilla/5.0"}
    params = {
        "period1": period1,
        "period2": period2,
        "interval": "1d",
        "includeAdjustedClose": "true",
    }

    for attempt in range(max_retries):
        url = CHART_URLS[attempt % len(CHART_URLS)].format(ticker=ticker)
        try:
            resp = session.get(url, params=params, headers=headers, timeout=20)
            if resp.status_code == 200:
                payload = resp.json()
                result = (payload.get("chart") or {}).get("result")
                if not result:
                    return None
                node = result[0]
                ts_list = node.get("timestamp") or []
                indicators = node.get("indicators") or {}
                quotes = (indicators.get("quote") or [{}])[0]
                adj = (indicators.get("adjclose") or [{}])[0].get("adjclose")
                if not ts_list or not quotes or not adj:
                    return None

                dates = (
                    pd.to_datetime(ts_list, unit="s", utc=True)
                    .tz_convert(ET_TZ)
                    .tz_localize(None)
                    .normalize()
                )
                df = pd.DataFrame(
                    {
                        "date": dates,
                        "ticker": ticker,
                        "open_raw": pd.to_numeric(quotes.get("open"), errors="coerce"),
                        "high_raw": pd.to_numeric(quotes.get("high"), errors="coerce"),
                        "low_raw": pd.to_numeric(quotes.get("low"), errors="coerce"),
                        "close_raw": pd.to_numeric(quotes.get("close"), errors="coerce"),
                        "adj_close": pd.to_numeric(adj, errors="coerce"),
                        "volume": pd.to_numeric(quotes.get("volume"), errors="coerce"),
                    }
                )
                df = df.dropna(subset=["open_raw", "high_raw", "low_raw", "close_raw", "adj_close", "volume"]).copy()
                df = df[
                    (df["close_raw"] > 0)
                    & (df["open_raw"] > 0)
                    & (df["adj_close"] > 0)
                    & (df["volume"] >= 0)
                ].copy()
                if df.empty:
                    return None

                # Uniform split + dividend adjustment across OHLC so splits never trigger false stops
                factor = df["adj_close"] / df["close_raw"]
                out = pd.DataFrame(
                    {
                        "date": df["date"].values,
                        "ticker": ticker,
                        "open_raw": df["open_raw"].astype(float).values,
                        "close_raw": df["close_raw"].astype(float).values,
                        "open_adj": (df["open_raw"] * factor).astype(float).values,
                        "high_adj": (df["high_raw"] * factor).astype(float).values,
                        "low_adj": (df["low_raw"] * factor).astype(float).values,
                        "close_adj": df["adj_close"].astype(float).values,
                        "volume": df["volume"].astype(float).values,
                        "dollar_vol": (df["close_raw"] * df["volume"]).astype(float).values,
                    }
                )
                out = out.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
                out["high_adj"] = np.maximum(out["high_adj"], np.maximum(out["open_adj"], out["close_adj"]))
                out["low_adj"] = np.minimum(out["low_adj"], np.minimum(out["open_adj"], out["close_adj"]))
                return out
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.2 * (2**attempt))
                continue
            return None
        except Exception as exc:
            logger.debug("Chart fetch %s attempt %d error: %s", ticker, attempt + 1, exc)
            time.sleep(1.0 * (attempt + 1))
    return None


def download_market_data(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download and clean daily OHLCV for SPY + multi-sector equity universe."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not force and OHLCV_PATH.exists() and SPY_PATH.exists():
        ohlcv = pd.read_parquet(OHLCV_PATH)
        spy = pd.read_parquet(SPY_PATH)
        logger.info(
            "Loaded cached market data: %d tickers (%d rows), SPY (%d rows)",
            ohlcv["ticker"].nunique(),
            len(ohlcv),
            len(spy),
        )
        return ohlcv, spy

    p1 = _to_unix(MARKET_START_DATE)
    p2 = _to_unix(MARKET_END_DATE)

    logger.info("Downloading SPY benchmark (%s to %s)...", MARKET_START_DATE, MARKET_END_DATE)
    spy_df = _download_single_chart(BENCHMARK_TICKER, p1, p2)
    if spy_df is None or len(spy_df) < 3000:
        raise RuntimeError("Failed to download valid SPY history.")

    tickers = list(UNIVERSE_TICKERS)
    logger.info("Downloading %d universe tickers via Yahoo v8 chart API (6 threads)...", len(tickers))
    all_frames: list[pd.DataFrame] = []

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_download_single_chart, tk, p1, p2): tk for tk in tickers}
        done = 0
        for fut in as_completed(futs):
            tk = futs[fut]
            df_tk = fut.result()
            done += 1
            if df_tk is None:
                logger.warning("Dropping %s: no valid data downloaded", tk)
            else:
                in_exp = df_tk[(df_tk["date"] >= "2010-01-01") & (df_tk["date"] <= "2023-12-31")]
                if len(in_exp) < 1000:
                    logger.warning("Dropping %s: only %d trading days in 2010-2023 (<1000)", tk, len(in_exp))
                else:
                    all_frames.append(df_tk)
            if done % 50 == 0 or done == len(futs):
                logger.info("Market download progress: %d / %d (%d clean)", done, len(futs), len(all_frames))

    if not all_frames:
        raise RuntimeError("No valid equity OHLCV frames downloaded.")

    ohlcv_df = pd.concat(all_frames, ignore_index=True)
    ohlcv_df = ohlcv_df.sort_values(["ticker", "date"]).reset_index(drop=True)

    spy_df.to_parquet(SPY_PATH, index=False)
    ohlcv_df.to_parquet(OHLCV_PATH, index=False)
    logger.info(
        "Saved OHLCV (%d clean tickers, %d rows) and SPY (%d rows).",
        ohlcv_df["ticker"].nunique(),
        len(ohlcv_df),
        len(spy_df),
    )
    return ohlcv_df, spy_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    download_market_data()
