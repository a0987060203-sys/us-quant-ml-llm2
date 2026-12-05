"""V3: strictly causal wide-panel features + daily breakout / episodic-pivot signals.

Every array is (dates x tickers). Row t only uses data with date <= t (rolling windows,
shift(1) for reference levels). Signals computed at close of t are executed at open of t+1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import OHLCV_PATH, SEC_PIT_PATH, SPY_PATH


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    tickers: list[str]
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    v: np.ndarray
    close_raw: np.ndarray
    feats: dict[str, np.ndarray]
    spy_c: np.ndarray
    spy_o: np.ndarray
    spy_regime_ok: np.ndarray  # SPY close > SMA200 (causal)


def _w(df: pd.DataFrame, col: str, dates, tickers) -> pd.DataFrame:
    return df.pivot(index="date", columns="ticker", values=col).reindex(index=dates, columns=tickers)


def load_panel(tickers: list[str] | None = None, universe: str = "all") -> Panel:
    """universe: 'core' (V2's 247), 'ext' (S&P400 + seeded 100 of S&P600), 'all'."""
    from src.config import RAW_DIR
    parts = []
    if universe in ("core", "all"):
        parts.append(pd.read_parquet(OHLCV_PATH))
    if universe in ("ext", "all"):
        parts.append(pd.read_parquet(RAW_DIR / "ohlcv_ext.parquet"))
    ohlcv = pd.concat(parts, ignore_index=True)
    spy = pd.read_parquet(SPY_PATH).sort_values("date")
    if tickers is not None:
        ohlcv = ohlcv[ohlcv.ticker.isin(tickers)]
    dates = pd.DatetimeIndex(sorted(spy["date"].unique()))
    tks = sorted(ohlcv.ticker.unique())
    o, h, l, c, v = (_w(ohlcv, k, dates, tks) for k in ("open_adj", "high_adj", "low_adj", "close_adj", "volume"))
    cr = _w(ohlcv, "close_raw", dates, tks)
    dv = _w(ohlcv, "dollar_vol", dates, tks)

    f: dict[str, pd.DataFrame] = {}
    for n in (10, 20, 50, 150, 200):
        f[f"sma{n}"] = c.rolling(n, min_periods=n).mean()
    prev_c = c.shift(1)
    tr = np.maximum(np.maximum((h - l).values, (h - prev_c).abs().values), (l - prev_c).abs().values)
    tr = pd.DataFrame(tr, index=dates, columns=tks)
    f["atr14"] = tr.rolling(14, min_periods=14).mean()
    f["atr_pct"] = f["atr14"] / c
    rng = (h - l) / c
    f["adr20"] = (h / l - 1).rolling(20, min_periods=20).mean()
    f["contraction"] = rng.rolling(10, min_periods=10).mean() / rng.rolling(60, min_periods=60).mean()
    f["hi252"] = c.rolling(252, min_periods=200).max()
    f["lo252"] = c.rolling(252, min_periods=200).min()
    for n in (20, 55):
        f[f"bo{n}"] = c.shift(1).rolling(n, min_periods=n).max()  # prior-N-day closing high (excl. today)
    f["vol_ratio"] = v / v.shift(1).rolling(50, min_periods=50).mean()
    f["gap"] = o / prev_c - 1.0
    f["ret126"] = c / c.shift(126) - 1.0
    f["ret63"] = c / c.shift(63) - 1.0
    f["sma200_slope"] = f["sma200"] / f["sma200"].shift(20) - 1.0
    f["rs_rank"] = f["ret126"].rank(axis=1, pct=True)
    f["rs_rank63"] = f["ret63"].rank(axis=1, pct=True)
    f["dollar_vol_med20"] = dv.rolling(20, min_periods=20).median()
    f["close_in_range"] = (c - l) / (h - l).replace(0, np.nan)

    # PIT fundamentals: value known from effective_date (next trading day after filing)
    pit_parts = []
    if universe in ("core", "all"):
        pit_parts.append(pd.read_parquet(SEC_PIT_PATH))
    if universe in ("ext", "all"):
        pit_parts.append(pd.read_parquet(RAW_DIR / "sec_pit_ext.parquet"))
    pit = pd.concat(pit_parts, ignore_index=True)
    pit["effective_date"] = pd.to_datetime(pit["effective_date"])
    for col in ("pit_rev_yoy", "pit_rev_accel", "pit_eps_yoy_std"):
        wide = pit.pivot_table(index="effective_date", columns="ticker", values=col, aggfunc="last")
        wide = wide.reindex(wide.index.union(dates)).sort_index().ffill().reindex(dates).reindex(columns=tks)
        f[col] = wide
    ev = pit.assign(x=1.0).pivot_table(index="effective_date", columns="ticker", values="x", aggfunc="max")
    f["earn_day"] = ev.reindex(dates).reindex(columns=tks).fillna(0.0)  # 1.0 on first tradable day after a filing

    spy_c = spy.set_index("date")["close_adj"].reindex(dates)
    spy_o = spy.set_index("date")["open_adj"].reindex(dates)
    regime = (spy_c > spy_c.rolling(200, min_periods=200).mean()).values

    return Panel(
        dates=dates,
        tickers=tks,
        o=o.values,
        h=h.values,
        l=l.values,
        c=c.values,
        v=v.values,
        close_raw=cr.values,
        feats={k: x.values for k, x in f.items()},
        spy_c=spy_c.values,
        spy_o=spy_o.values,
        spy_regime_ok=regime,
    )


def make_signals(p: Panel, mode: str = "A", *, adr_min: float = 0.025, rs_min: float = 0.7,
                 vol_min: float = 1.4, bo_n: int = 55, contr_max: float = 0.9, ext_max: float = 1.30,
                 gap_min: float = 0.07, ep_vol: float = 2.5, require_fund: float | None = None,
                 require_earn_for_ep: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return (signal_bool, score) at close of t. mode: A=VCP breakout, B=Episodic pivot, AB=union."""
    F = p.feats
    c = p.c
    liq = (F["dollar_vol_med20"] >= 5e6) & (p.close_raw >= 5.0)
    trend = (c > F["sma50"]) & (F["sma50"] > F["sma200"]) & (F["sma200_slope"] > 0) & (c >= 0.75 * F["hi252"]) \
        & (c >= 1.3 * F["lo252"])
    adr = F["adr20"] >= adr_min
    A = liq & trend & adr & (F["rs_rank"] >= rs_min) & (c >= F[f"bo{bo_n}"]) & (F["vol_ratio"] >= vol_min) \
        & (F["contraction"] <= contr_max) & (c / F["sma50"] <= ext_max)
    ep_base = liq & (F["gap"] >= gap_min) & (F["vol_ratio"] >= ep_vol) & (c >= p.o * 0.99) & (c >= 0.7 * F["hi252"]) \
        & (c > F["sma200"]) & adr
    if require_earn_for_ep:
        ep_base = ep_base & ((F["earn_day"] > 0) | (np.roll(F["earn_day"], 1, axis=0) > 0))
    B = ep_base
    # L: relative-strength leaders (no breakout-bar chase); LE: leader + moderate gap/volume pivot
    L = liq & trend & adr & (F["rs_rank"] >= 0.9) & (c >= 0.9 * F["hi252"]) & (c / F["sma50"] <= 1.25) \
        & (F["sma50"] > F["sma150"])
    LE = liq & adr & (F["rs_rank"] >= 0.8) & (F["gap"] >= 0.04) & (F["vol_ratio"] >= 2.0) & (c >= p.o * 0.99) \
        & (c > F["sma50"]) & (c > F["sma200"]) & (c >= 0.8 * F["hi252"])
    sig = {"A": A, "B": B, "AB": A | B, "L": L, "LE": LE, "L+LE": L | LE}[mode]
    if require_fund is not None:
        fund = (np.nan_to_num(F["pit_rev_yoy"], nan=-1.0) >= require_fund)
        sig = sig & fund
    score = np.where(sig, np.nan_to_num(F["rs_rank"], nan=0.0) + 0.5 * np.nan_to_num(F["rs_rank63"], nan=0.0), -1.0)
    sig = np.asarray(sig, dtype=bool) & np.isfinite(c)
    return sig, score
