"""US trading calendar and strictly causal ET timestamp alignment utilities."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from datetime import date, datetime, timezone
from typing import Iterable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ET_TZ = ZoneInfo("America/New_York")
MARKET_CLOSE_HMS = (16, 0, 0)


class TradingCalendar:
    """NYSE/SPY trading calendar with fast O(log N) causal date mapping."""

    def __init__(self, trading_dates: Iterable[pd.Timestamp | datetime | date | str]) -> None:
        dt_idx = pd.to_datetime(list(trading_dates), errors="coerce").dropna()
        normalized = pd.DatetimeIndex(dt_idx).normalize().unique().sort_values()
        if len(normalized) == 0:
            raise ValueError("TradingCalendar requires at least one valid trading date.")
        self.timestamps: pd.DatetimeIndex = normalized
        self.dates: list[date] = [ts.date() for ts in normalized]
        self.date_set: set[date] = set(self.dates)
        self._date_to_idx: dict[date, int] = {d: i for i, d in enumerate(self.dates)}

    def is_trading_day(self, d: date | pd.Timestamp) -> bool:
        if isinstance(d, pd.Timestamp):
            d = d.date()
        return d in self.date_set

    def next_trading_day_on_or_after(self, d: date | pd.Timestamp) -> date | None:
        if isinstance(d, pd.Timestamp):
            d = d.date()
        idx = bisect_left(self.dates, d)
        if idx >= len(self.dates):
            return None
        return self.dates[idx]

    def next_trading_day_strictly_after(self, d: date | pd.Timestamp) -> date | None:
        if isinstance(d, pd.Timestamp):
            d = d.date()
        idx = bisect_right(self.dates, d)
        if idx >= len(self.dates):
            return None
        return self.dates[idx]

    def offset_trading_days(self, d: date | pd.Timestamp, n: int) -> date | None:
        if isinstance(d, pd.Timestamp):
            d = d.date()
        idx = self._date_to_idx.get(d)
        if idx is None:
            return None
        target = idx + n
        if target < 0 or target >= len(self.dates):
            return None
        return self.dates[target]

    def trading_day_index(self, d: date | pd.Timestamp) -> int | None:
        if isinstance(d, pd.Timestamp):
            d = d.date()
        return self._date_to_idx.get(d)

    def is_week_last_trading_day(self, d: date | pd.Timestamp) -> bool:
        """Deterministic NYSE schedule check: True if next trading day is in a new ISO week."""
        if isinstance(d, pd.Timestamp):
            d = d.date()
        idx = self._date_to_idx.get(d)
        if idx is None:
            return False
        if idx + 1 < len(self.dates):
            nxt = self.dates[idx + 1]
            return nxt.isocalendar()[:2] != d.isocalendar()[:2]
        return d.weekday() >= 4

    def week_end_mask(self, dates_series: pd.Series) -> np.ndarray:
        parsed = pd.to_datetime(dates_series).dt.date
        return np.array([self.is_week_last_trading_day(d) for d in parsed], dtype=bool)


def parse_utc_timestamp(ts_val: str | datetime | pd.Timestamp) -> datetime | None:
    """Parse timestamp string (including FNSPID '... UTC' format) to timezone-aware UTC datetime."""
    if ts_val is None or (isinstance(ts_val, float) and np.isnan(ts_val)):
        return None
    if isinstance(ts_val, pd.Timestamp):
        if pd.isna(ts_val):
            return None
        dt = ts_val.to_pydatetime()
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    if isinstance(ts_val, datetime):
        if ts_val.tzinfo is None:
            return ts_val.replace(tzinfo=timezone.utc)
        return ts_val.astimezone(timezone.utc)

    s = str(ts_val).strip()
    if not s:
        return None
    if s.endswith(" UTC"):
        s = s[:-4].strip()
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        return dt
    except ValueError:
        pass
    ts = pd.to_datetime(s, utc=True, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.to_pydatetime()


def align_timestamp_to_effective_date(
    ts_val: str | datetime | pd.Timestamp,
    cal: TradingCalendar,
) -> pd.Timestamp | None:
    """Align a news/event timestamp to US/Eastern effective trading date with zero lookahead.

    Rules:
    1. Midnight UTC (`00:00:00 UTC`) indicates date-only/unverified intraday timestamp in FNSPID.
       Conservatively treat it as potentially after-hours on that calendar date and shift
       to the next trading day strictly after that calendar date.
    2. Otherwise convert UTC -> America/New_York (ET).
       - If `et_dt.date()` is a trading day AND `et_dt.time() < 16:00:00`, effective_date = `et_dt.date()`.
       - Else (after close >= 16:00:00 ET, weekend, or holiday), shift to next trading day strictly after `et_dt.date()`.
    """
    dt_utc = parse_utc_timestamp(ts_val)
    if dt_utc is None:
        return None

    # Conservative date-only rule for 00:00:00 UTC records
    if dt_utc.hour == 0 and dt_utc.minute == 0 and dt_utc.second == 0 and dt_utc.microsecond == 0:
        eff = cal.next_trading_day_strictly_after(dt_utc.date())
        return pd.Timestamp(eff) if eff is not None else None

    et_dt = dt_utc.astimezone(ET_TZ)
    et_date = et_dt.date()
    if cal.is_trading_day(et_date) and (et_dt.hour, et_dt.minute, et_dt.second) < MARKET_CLOSE_HMS:
        return pd.Timestamp(et_date)

    eff = cal.next_trading_day_strictly_after(et_date)
    return pd.Timestamp(eff) if eff is not None else None
