"""L0: Strictly Point-in-Time (PIT) SEC EDGAR XBRL fundamentals & ticker metadata."""

from __future__ import annotations

import json
import logging
import time
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.config import (
    RAW_DIR,
    SEC_PIT_PATH,
    SPY_PATH,
    TICKER_META_PATH,
    UNIVERSE_TICKERS,
)
from src.utils.calendar import TradingCalendar

logger = logging.getLogger(__name__)

SEC_HEADERS = {
    "User-Agent": "USQuantResearch/1.0 (quant.research@example.com)",
    "Accept-Encoding": "gzip, deflate",
}

REVENUE_TAGS = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    "SalesRevenueServicesNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "InterestAndDividendIncomeOperating",
    "RevenuesNetOfInterestExpense",
    "TotalRevenuesAndOtherIncome",
]

EPS_TAGS = [
    "EarningsPerShareDiluted",
    "EarningsPerShareBasic",
]


def _sec_get_json(url: str, session: requests.Session, max_retries: int = 4) -> dict[str, Any] | None:
    for attempt in range(max_retries):
        try:
            resp = session.get(url, headers=SEC_HEADERS, timeout=20)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 404:
                return None
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (2**attempt))
                continue
            logger.warning("SEC HTTP %d for %s", resp.status_code, url)
            return None
        except Exception as exc:
            logger.debug("SEC request error for %s: %s", url, exc)
            time.sleep(1.0 * (attempt + 1))
    return None


def fetch_ticker_metadata(tickers: list[str], force: bool = False) -> dict[str, dict[str, Any]]:
    """Fetch SEC ticker -> (cik, company_title) mapping for masking and XBRL queries."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not force and TICKER_META_PATH.exists():
        with open(TICKER_META_PATH, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if len(cached) >= len(tickers) * 0.8:
            return cached

    session = requests.Session()
    data = _sec_get_json("https://www.sec.gov/files/company_tickers.json", session)
    if not data:
        raise RuntimeError("Failed to download SEC company_tickers.json")

    by_ticker: dict[str, dict[str, Any]] = {}
    target_set = set(tickers)
    for row in data.values():
        tk = str(row.get("ticker", "")).upper().strip()
        if tk in target_set:
            by_ticker[tk] = {
                "cik": int(row["cik_str"]),
                "title": str(row.get("title", "")).strip(),
            }

    # Handle dash/dot class tickers like BRK-B -> BRK.B if needed
    with open(TICKER_META_PATH, "w", encoding="utf-8") as f:
        json.dump(by_ticker, f, indent=2, sort_keys=True)
    logger.info("Saved SEC ticker metadata for %d / %d tickers.", len(by_ticker), len(tickers))
    return by_ticker


def _extract_pit_quarterly_series(
    us_gaap: dict[str, Any],
    candidate_tags: list[str],
    unit_Filter: str,
) -> pd.DataFrame:
    """Extract earliest-filed PIT quarterly observations, deriving Q4 from FY - (Q1+Q2+Q3) safely."""
    q_records: list[dict[str, Any]] = []
    fy_records: list[dict[str, Any]] = []

    for tag in candidate_tags:
        node = us_gaap.get(tag)
        if not node:
            continue
        units = node.get("units", {})
        items = units.get(unit_Filter)
        if not items:
            # Take first matching unit containing USD or shares
            for u_name, u_items in units.items():
                if unit_Filter in u_name:
                    items = u_items
                    break
        if not items:
            continue

        for it in items:
            form = str(it.get("form", ""))
            if form not in ("10-Q", "10-K", "10-Q/A", "10-K/A"):
                continue
            start_s = it.get("start")
            end_s = it.get("end")
            filed_s = it.get("filed")
            val = it.get("val")
            if not (start_s and end_s and filed_s) or val is None:
                continue
            try:
                d_start = datetime.strptime(start_s, "%Y-%m-%d").date()
                d_end = datetime.strptime(end_s, "%Y-%m-%d").date()
                d_filed = datetime.strptime(filed_s, "%Y-%m-%d").date()
                fval = float(val)
            except (ValueError, TypeError):
                continue

            span = (d_end - d_start).days
            rec = {
                "start": d_start,
                "end": d_end,
                "filed": d_filed,
                "val": fval,
                "fy": it.get("fy"),
                "fp": str(it.get("fp", "")),
                "form": form,
                "tag": tag,
            }
            if 70 <= span <= 110:
                q_records.append(rec)
            elif 340 <= span <= 385 and form in ("10-K", "10-K/A"):
                fy_records.append(rec)

    if not q_records:
        return pd.DataFrame(columns=["end", "filed", "val"])

    q_df = pd.DataFrame(q_records)
    # Keep earliest filed observation per fiscal period end (strictly avoid future restatement leakage)
    q_df = q_df.sort_values(["end", "filed", "tag"]).drop_duplicates(subset=["end"], keep="first")

    derived_q4: list[dict[str, Any]] = []
    if fy_records:
        fy_df = (
            pd.DataFrame(fy_records)
            .sort_values(["end", "filed", "tag"])
            .drop_duplicates(subset=["end"], keep="first")
        )
        existing_ends = set(q_df["end"])
        for _, fy_row in fy_df.iterrows():
            fy_end = fy_row["end"]
            if fy_end in existing_ends:
                continue
            fy_start = fy_row["start"]
            fy_filed = fy_row["filed"]
            # Must use ONLY standalone quarters already filed on or before FY_filed inside [fy_start, fy_end)
            prior_qs = q_df[
                (q_df["start"] >= pd.Timestamp(fy_start).date() if isinstance(fy_start, pd.Timestamp) else q_df["start"] >= fy_start)
                & (q_df["end"] < fy_end)
                & (q_df["filed"] <= fy_filed)
            ]
            if len(prior_qs) == 3:
                q4_val = float(fy_row["val"]) - float(prior_qs["val"].sum())
                derived_q4.append(
                    {
                        "start": prior_qs["end"].max(),
                        "end": fy_end,
                        "filed": fy_filed,
                        "val": q4_val,
                        "fy": fy_row["fy"],
                        "fp": "Q4",
                        "form": fy_row["form"],
                        "tag": fy_row["tag"],
                    }
                )

    if derived_q4:
        q_df = pd.concat([q_df, pd.DataFrame(derived_q4)], ignore_index=True)
        q_df = q_df.sort_values(["end", "filed"]).drop_duplicates(subset=["end"], keep="first")

    # Sort strictly by filing date (and end date for tie-break)
    q_df = q_df.sort_values(["filed", "end"]).reset_index(drop=True)
    return q_df[["end", "filed", "val"]]


def _compute_pit_metrics_for_ticker(
    ticker: str,
    rev_df: pd.DataFrame,
    eps_df: pd.DataFrame,
    cal: TradingCalendar,
) -> pd.DataFrame:
    """Compute strictly PIT YoY revenue growth, acceleration, and EPS surprise proxy by filing date."""
    events: list[dict[str, Any]] = []

    # Build chronological filing events without peeking at future filings
    rev_history: list[tuple[date, date, float]] = []
    eps_history: list[tuple[date, date, float]] = []

    all_filings: list[tuple[date, str, date, float]] = []
    for _, r in rev_df.iterrows():
        all_filings.append((r["filed"], "rev", r["end"], float(r["val"])))
    for _, r in eps_df.iterrows():
        all_filings.append((r["filed"], "eps", r["end"], float(r["val"])))
    all_filings.sort(key=lambda x: (x[0], x[2], x[1]))

    def _find_yoy_prior(hist: list[tuple[date, date, float]], curr_end: date) -> tuple[float | None, float | None]:
        # Same fiscal quarter ~365 days prior (330..400 days before curr_end), already filed
        prior_yoy = None
        for _, p_end, p_val in reversed(hist):
            delta = (curr_end - p_end).days
            if 330 <= delta <= 400:
                prior_yoy = p_val
                break
        return prior_yoy, (hist[-1][2] if hist else None)

    prev_rev_yoy: float | None = None
    last_rev_yoy: float | None = None
    last_eps_yoy: float | None = None

    # Group updates occurring on the same filing date
    idx = 0
    while idx < len(all_filings):
        fdate = all_filings[idx][0]
        while idx < len(all_filings) and all_filings[idx][0] == fdate:
            _, kind, end_d, val = all_filings[idx]
            if kind == "rev":
                prior_yoy, _ = _find_yoy_prior(rev_history, end_d)
                if prior_yoy is not None and abs(prior_yoy) > 1e5:
                    rev_yoy = (val - prior_yoy) / abs(prior_yoy)
                    rev_yoy = float(np.clip(rev_yoy, -1.0, 3.0))
                    prev_rev_yoy = last_rev_yoy
                    last_rev_yoy = rev_yoy
                rev_history.append((fdate, end_d, val))
            else:
                prior_yoy, _ = _find_yoy_prior(eps_history, end_d)
                if prior_yoy is not None:
                    # Standardized YoY EPS change scaled by recent historical EPS dispersion (causal)
                    past_vals = [abs(x[2]) for x in eps_history[-8:]]
                    scale = max(float(np.median(past_vals)) if past_vals else 1.0, 0.25)
                    last_eps_yoy = float(np.clip((val - prior_yoy) / scale, -3.0, 3.0))
                eps_history.append((fdate, end_d, val))
            idx += 1

        eff_date = cal.next_trading_day_strictly_after(fdate)
        if eff_date is None:
            continue
        rev_accel = (
            float(np.clip(last_rev_yoy - prev_rev_yoy, -2.0, 2.0))
            if (last_rev_yoy is not None and prev_rev_yoy is not None)
            else np.nan
        )
        events.append(
            {
                "ticker": ticker,
                "filed_date": pd.Timestamp(fdate),
                "effective_date": pd.Timestamp(eff_date),
                "pit_rev_yoy": last_rev_yoy if last_rev_yoy is not None else np.nan,
                "pit_rev_accel": rev_accel,
                "pit_eps_yoy_std": last_eps_yoy if last_eps_yoy is not None else np.nan,
            }
        )

    if not events:
        return pd.DataFrame(
            columns=["ticker", "filed_date", "effective_date", "pit_rev_yoy", "pit_rev_accel", "pit_eps_yoy_std"]
        )
    df = pd.DataFrame(events)
    df = df.sort_values(["effective_date", "filed_date"]).drop_duplicates(subset=["effective_date"], keep="last")
    return df


def download_sec_pit_fundamentals(tickers: list[str], force: bool = False) -> pd.DataFrame:
    """Download SEC EDGAR XBRL companyfacts and build strictly PIT fundamentals."""
    if not force and SEC_PIT_PATH.exists():
        df = pd.read_parquet(SEC_PIT_PATH)
        logger.info("Loaded cached SEC PIT fundamentals: %d rows across %d tickers", len(df), df["ticker"].nunique())
        return df

    if not SPY_PATH.exists():
        raise RuntimeError("SPY market data must be downloaded before SEC PIT alignment.")
    spy_df = pd.read_parquet(SPY_PATH)
    cal = TradingCalendar(spy_df["date"])

    meta = fetch_ticker_metadata(tickers, force=force)
    session = requests.Session()
    all_rows: list[pd.DataFrame] = []

    logger.info("Fetching SEC EDGAR companyfacts for %d tickers (rate-limited <=7 req/s)...", len(tickers))
    for i, tk in enumerate(tickers):
        info = meta.get(tk)
        if not info:
            continue
        cik = int(info["cik"])
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
        data = _sec_get_json(url, session)
        if data:
            us_gaap = data.get("facts", {}).get("us-gaap", {})
            if us_gaap:
                rev_df = _extract_pit_quarterly_series(us_gaap, REVENUE_TAGS, "USD")
                eps_df = _extract_pit_quarterly_series(us_gaap, EPS_TAGS, "USD/shares")
                if not rev_df.empty or not eps_df.empty:
                    tk_df = _compute_pit_metrics_for_ticker(tk, rev_df, eps_df, cal)
                    if not tk_df.empty:
                        all_rows.append(tk_df)
        if (i + 1) % 30 == 0:
            logger.info("SEC PIT progress: %d / %d tickers processed", i + 1, len(tickers))
        time.sleep(0.15)

    if not all_rows:
        out = pd.DataFrame(
            columns=["ticker", "filed_date", "effective_date", "pit_rev_yoy", "pit_rev_accel", "pit_eps_yoy_std"]
        )
    else:
        out = pd.concat(all_rows, ignore_index=True)
        out = out.sort_values(["ticker", "effective_date"]).reset_index(drop=True)

    out.to_parquet(SEC_PIT_PATH, index=False)
    logger.info("Saved SEC PIT fundamentals: %d rows across %d tickers.", len(out), out["ticker"].nunique())
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    download_sec_pit_fundamentals(UNIVERSE_TICKERS)
