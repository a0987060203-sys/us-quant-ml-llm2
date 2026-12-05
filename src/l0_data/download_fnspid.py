"""L0: Stream FNSPID historical US equity news (2010-2023) via HTTP Range requests."""

from __future__ import annotations

import bisect
import csv
import io
import logging
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pandas as pd
import requests

from src.config import (
    FNSPID_NEWS_PATH,
    NEWS_END_DATE,
    NEWS_START_DATE,
    RAW_DIR,
    SPY_PATH,
    UNIVERSE_SET,
    UNIVERSE_TICKERS,
)
from src.utils.calendar import TradingCalendar, align_timestamp_to_effective_date

csv.field_size_limit(10_000_000)
logger = logging.getLogger(__name__)

ALL_EXT_URL = "https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/All_external.csv"
NASDAQ_EXT_URL = "https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/nasdaq_exteral_data.csv"

NASDAQ_ROW_START_RE = re.compile(rb"(?:^|\n)\d+\.0,\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} UTC,")
ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _clean_text(text: str, max_len: int) -> str:
    if not text:
        return ""
    s = " ".join(str(text).split())
    if len(s) > max_len:
        s = s[: max_len - 3].rstrip() + "..."
    return s


def _make_snippet(article: str, lsa_summary: str) -> str:
    if lsa_summary and str(lsa_summary).strip() and str(lsa_summary).lower() != "nan":
        return _clean_text(lsa_summary, 320)
    return _clean_text(article, 320)


def _fetch_range_bytes(session: requests.Session, url: str, start: int, end: int, timeout: int = 30) -> bytes:
    headers = {"User-Agent": "Mozilla/5.0", "Range": f"bytes={start}-{end}"}
    for attempt in range(4):
        try:
            r = session.get(url, headers=headers, timeout=timeout)
            if r.status_code in (200, 206):
                return r.content
        except Exception as exc:
            logger.debug("Range fetch retry %d (%d-%d): %s", attempt + 1, start, end, exc)
    return b""


def _stream_benzinga_all_external(universe: set[str]) -> list[dict[str, Any]]:
    """Stream bytes 0..355MB of All_external.csv (all Benzinga stock-tagged rows)."""
    logger.info("Streaming Benzinga slice (0..355MB) from FNSPID All_external.csv...")
    session = requests.Session()
    headers = {"User-Agent": "Mozilla/5.0", "Range": "bytes=0-355000000"}
    records: list[dict[str, Any]] = []
    seen_tagged = 0
    empty_streak = 0

    with tempfile.TemporaryFile(mode="w+b") as tmp:
        with session.get(ALL_EXT_URL, headers=headers, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    tmp.write(chunk)
        tmp.seek(0)
        text_stream = io.TextIOWrapper(tmp, encoding="utf-8", errors="replace", newline="")
        reader = csv.reader(text_stream)
        header = next(reader, None)
        if not header:
            return records

        for row in reader:
            if len(row) < 5:
                continue
            tk = row[2].strip().upper()
            if not tk:
                if seen_tagged > 1000:
                    empty_streak += 1
                    if empty_streak > 2000:
                        break
                continue
            seen_tagged += 1
            empty_streak = 0
            if tk not in universe:
                continue
            date_s = row[0].strip()
            if not (NEWS_START_DATE <= date_s[:10] <= NEWS_END_DATE):
                continue
            title = _clean_text(row[1], 240)
            if not title:
                continue
            article = row[6] if len(row) > 6 else ""
            lsa = row[7] if len(row) > 7 else ""
            records.append(
                {
                    "date_utc": date_s,
                    "ticker": tk,
                    "title": title,
                    "snippet": _make_snippet(article, lsa),
                    "publisher": _clean_text(row[4] if len(row) > 4 else "Benzinga", 48),
                    "url": _clean_text(row[3], 200),
                    "source": "fnspid_benzinga",
                }
            )
    logger.info("Extracted %d Benzinga records for universe.", len(records))
    return records


def _resolve_url(url: str) -> tuple[str, int]:
    s = requests.Session()
    r = s.head(url, headers={"User-Agent": "Mozilla/5.0"}, allow_redirects=True, timeout=20)
    size = int(r.headers.get("Content-Length", "23232979597"))
    return r.url, size


def _find_nasdaq_end(session: requests.Session, url: str, total_size: int) -> int:
    """Find byte offset where numbered Nasdaq rows end in nasdaq_exteral_data.csv."""
    lo, hi = int(15.5 * 1024**3), min(total_size - 1, int(16.8 * 1024**3))
    while hi - lo > 2_000_000:
        mid = (lo + hi) // 2
        raw = _fetch_range_bytes(session, url, mid, mid + 524_288)
        if NASDAQ_ROW_START_RE.search(raw):
            lo = mid
        else:
            hi = mid
    return hi + 524_288


def _probe_symbols_at(session: requests.Session, url: str, pos: int, nas_end: int) -> list[str]:
    """Read window at pos, find first clean numbered CSV record, parse symbols."""
    for span in (262_144, 1_048_576):
        end = min(nas_end, pos + span)
        raw = _fetch_range_bytes(session, url, pos, end)
        m = NASDAQ_ROW_START_RE.search(raw)
        if not m:
            continue
        start_idx = m.start()
        if raw[start_idx : start_idx + 1] == b"\n":
            start_idx += 1
        text = raw[start_idx:].decode("utf-8", errors="replace")
        reader = csv.reader(io.StringIO(text))
        syms: list[str] = []
        try:
            for row in reader:
                if len(row) >= 5 and row[0].endswith(".0") and row[1].endswith(" UTC"):
                    tk = row[3].strip().upper()
                    if tk and len(tk) <= 10:
                        syms.append(tk)
        except csv.Error:
            pass
        if len(syms) > 1:
            return syms[:-1]
        if syms:
            return syms
    return []


def _locate_nasdaq_ticker_ranges(
    url: str,
    tickers: list[str],
    nas_end: int,
) -> dict[str, tuple[int, int]]:
    """Build coarse 256-point byte index, then bisect exact byte spans in parallel."""
    n_grid = 256
    step = nas_end // n_grid
    grid_positions = [i * step for i in range(n_grid)]
    grid_syms: list[tuple[int, str]] = []

    def _probe_job(p: int) -> tuple[int, str | None]:
        s = requests.Session()
        syms = _probe_symbols_at(s, url, p, nas_end)
        return p, (syms[0] if syms else None)

    logger.info("Building 256-point coarse byte index across %.2f GB Nasdaq block...", nas_end / 1e9)
    with ThreadPoolExecutor(max_workers=12) as ex:
        results = list(ex.map(_probe_job, grid_positions))
    for p, sym in sorted(results):
        if sym is not None:
            grid_syms.append((p, sym))

    if not grid_syms:
        raise RuntimeError("Failed to build coarse byte index on nasdaq_exteral_data.csv")
    logger.info("Coarse byte index complete (%d anchors). Bisecting %d tickers...", len(grid_syms), len(tickers))

    grid_offsets = [x[0] for x in grid_syms]
    grid_first_tk = [x[1] for x in grid_syms]

    def _locate_one(tk: str) -> tuple[str, tuple[int, int] | None]:
        s = requests.Session()
        idx_l = bisect.bisect_left(grid_first_tk, tk)
        idx_r = bisect.bisect_right(grid_first_tk, tk)
        c_lo = grid_offsets[max(0, idx_l - 2)]
        c_hi = grid_offsets[min(len(grid_offsets) - 1, idx_r + 1)] if idx_r + 1 < len(grid_offsets) else nas_end
        if c_hi <= c_lo:
            c_hi = min(nas_end, c_lo + step * 3)

        lo, hi = c_lo, c_hi
        while hi - lo > 524_288:
            mid = (lo + hi) // 2
            syms = _probe_symbols_at(s, url, mid, nas_end)
            if not syms or syms[0] >= tk:
                hi = mid
            else:
                lo = mid
        s_byte = lo

        check_syms = set(_probe_symbols_at(s, url, s_byte, nas_end)) | set(
            _probe_symbols_at(s, url, min(nas_end, s_byte + 524_288), nas_end)
        )
        if tk not in check_syms:
            return tk, None

        lo2, hi2 = s_byte, c_hi
        while hi2 - lo2 > 524_288:
            mid = (lo2 + hi2) // 2
            syms = _probe_symbols_at(s, url, mid, nas_end)
            if not syms or syms[-1] > tk:
                hi2 = mid
            else:
                lo2 = mid
        e_byte = hi2
        return tk, (max(0, s_byte - 524_288), min(nas_end, e_byte + 524_288))

    ranges: dict[str, tuple[int, int]] = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        for tk, span in ex.map(_locate_one, sorted(tickers)):
            if span is not None:
                ranges[tk] = span

    logger.info("Located exact Nasdaq byte spans for %d / %d universe tickers.", len(ranges), len(tickers))
    return ranges


def _download_nasdaq_ticker_slice(url: str, ticker: str, start_b: int, end_b: int) -> list[dict[str, Any]]:
    """Stream one ticker's byte slice into a temp file and parse all clean rows."""
    session = requests.Session()
    headers = {"User-Agent": "Mozilla/5.0", "Range": f"bytes={start_b}-{end_b}"}
    records: list[dict[str, Any]] = []

    with tempfile.TemporaryFile(mode="w+b") as tmp:
        for attempt in range(4):
            try:
                tmp.seek(0)
                tmp.truncate(0)
                with session.get(url, headers=headers, stream=True, timeout=60) as resp:
                    if resp.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {resp.status_code}")
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            tmp.write(chunk)
                break
            except Exception as exc:
                if attempt == 3:
                    logger.warning("Failed Nasdaq slice for %s: %s", ticker, exc)
                    return records
        tmp.seek(0)
        head_probe = tmp.read(min(1_500_000, end_b - start_b + 1))
        m = NASDAQ_ROW_START_RE.search(head_probe)
        if not m:
            return records
        offset = m.start()
        if head_probe[offset : offset + 1] == b"\n":
            offset += 1
        tmp.seek(offset)
        text_stream = io.TextIOWrapper(tmp, encoding="utf-8", errors="replace", newline="")
        reader = csv.reader(text_stream)
        try:
            for row in reader:
                if len(row) < 5:
                    continue
                tk = row[3].strip().upper()
                if tk != ticker:
                    continue
                date_s = row[1].strip()
                if not (NEWS_START_DATE <= date_s[:10] <= NEWS_END_DATE):
                    continue
                title = _clean_text(row[2], 240)
                if not title:
                    continue
                article = row[7] if len(row) > 7 else ""
                lsa = row[8] if len(row) > 8 else ""
                records.append(
                    {
                        "date_utc": date_s,
                        "ticker": tk,
                        "title": title,
                        "snippet": _make_snippet(article, lsa),
                        "publisher": _clean_text(row[5] if len(row) > 5 else "Nasdaq", 48),
                        "url": _clean_text(row[4], 200),
                        "source": "fnspid_nasdaq",
                    }
                )
        except csv.Error:
            pass
    return records


def download_fnspid_news(tickers: list[str] | None = None, force: bool = False) -> pd.DataFrame:
    """Download, timestamp-align, and deduplicate FNSPID news (2010-2023) for the equity universe."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not force and FNSPID_NEWS_PATH.exists():
        df = pd.read_parquet(FNSPID_NEWS_PATH)
        logger.info("Loaded cached FNSPID news: %d rows across %d tickers", len(df), df["ticker"].nunique())
        return df

    if not SPY_PATH.exists():
        raise RuntimeError("SPY market data must be downloaded before news timestamp alignment.")
    spy_df = pd.read_parquet(SPY_PATH)
    cal = TradingCalendar(spy_df["date"])

    target_tickers = sorted(tickers or UNIVERSE_TICKERS)
    target_set = set(target_tickers)

    # Part A: Benzinga (2009-2020-06)
    all_records = _stream_benzinga_all_external(target_set)

    # Part B: Nasdaq (2010-2023-12)
    session = requests.Session()
    resolved_url, total_size = _resolve_url(NASDAQ_EXT_URL)
    nas_end = _find_nasdaq_end(session, resolved_url, total_size)
    logger.info("Nasdaq block ends around %.2f GB (total %.2f GB).", nas_end / 1e9, total_size / 1e9)

    ranges = _locate_nasdaq_ticker_ranges(resolved_url, target_tickers, nas_end)
    total_slice_bytes = sum(e - s for s, e in ranges.values())
    logger.info("Downloading %.2f GB across %d Nasdaq ticker slices (4 threads)...", total_slice_bytes / 1e9, len(ranges))

    nas_count = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {
            ex.submit(_download_nasdaq_ticker_slice, resolved_url, tk, s_b, e_b): tk
            for tk, (s_b, e_b) in ranges.items()
        }
        done_n = 0
        for fut in as_completed(futs):
            tk = futs[fut]
            recs = fut.result()
            nas_count += len(recs)
            all_records.extend(recs)
            done_n += 1
            if done_n % 30 == 0 or done_n == len(futs):
                logger.info("Nasdaq download progress: %d / %d tickers (%d articles)", done_n, len(futs), nas_count)

    df = pd.DataFrame(all_records)
    if df.empty:
        raise RuntimeError("FNSPID extraction produced zero articles.")

    logger.info("Aligning %d raw FNSPID articles to conservative ET trading calendar...", len(df))
    # Vectorize timestamp alignment over unique timestamps (10x faster!)
    uniq_ts = df["date_utc"].unique()
    ts_map = {ts: align_timestamp_to_effective_date(ts, cal) for ts in uniq_ts}
    df["effective_date"] = df["date_utc"].map(ts_map)
    df = df.dropna(subset=["effective_date"]).copy()
    df["effective_date"] = pd.to_datetime(df["effective_date"]).dt.normalize()
    df = df[(df["effective_date"] >= "2009-10-01") & (df["effective_date"] <= "2023-12-31")].copy()

    # Deduplicate by (ticker, effective_date, normalized title prefix)
    df["_dedup_key"] = df["title"].str.lower().str.replace(ALNUM_RE, "", regex=True).str[:80]
    df = (
        df.sort_values(["ticker", "effective_date", "source"])
        .drop_duplicates(subset=["ticker", "effective_date", "_dedup_key"], keep="first")
        .drop(columns=["_dedup_key"])
        .reset_index(drop=True)
    )

    df.to_parquet(FNSPID_NEWS_PATH, index=False)

    by_year = df[df["effective_date"] >= "2010-01-01"].groupby(df["effective_date"].dt.year).size()
    by_src = df.groupby("source").size().to_dict()
    logger.info(
        "Saved FNSPID news: %d deduplicated articles across %d tickers. Sources=%s",
        len(df),
        df["ticker"].nunique(),
        by_src,
    )
    logger.info("Articles by year (2010-2023):\n%s", by_year.to_string())
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    download_fnspid_news()
