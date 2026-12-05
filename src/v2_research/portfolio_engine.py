"""V2 Portfolio Rebalance & Catalyst Event Backtest Engines (T+1 Open, Realistic Friction, Zero Negative Cash)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    BEAR_SWITCH_CONSECUTIVE_DAYS,
    INITIAL_CAPITAL,
    SLIPPAGE_RATE,
)
from src.l3_backtest.engine import _calc_commission, compute_performance_metrics
from src.utils.calendar import TradingCalendar


@dataclass
class V2Holding:
    ticker: str
    entry_date: pd.Timestamp
    entry_price: float
    shares: float
    entry_cost: float
    buy_commission: float
    buy_slippage_cost: float
    stop_price: float | None = None
    holding_days: int = 0
    pending_exit_reason: str | None = None
    winner_lock: bool = False
    signal_date: pd.Timestamp | None = None
    signal_score: float = 0.0


def _build_spy_map(spy_df: pd.DataFrame) -> tuple[TradingCalendar, dict[pd.Timestamp, dict[str, Any]], list[pd.Timestamp]]:
    s = spy_df.copy()
    s["date"] = pd.to_datetime(s["date"]).dt.normalize().astype("datetime64[ns]")
    s = s.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    cal = TradingCalendar(s["date"])
    s["spy_sma200"] = s["close_adj"].rolling(200, min_periods=200).mean()
    below = (s["close_adj"] < s["spy_sma200"]).fillna(False).to_numpy()
    consec = np.zeros(len(s), dtype=int)
    cnt = 0
    for i, b in enumerate(below):
        cnt = cnt + 1 if b else 0
        consec[i] = cnt
    s["spy_consec_below"] = consec
    spy_map = s.set_index("date")[["open_adj", "high_adj", "low_adj", "close_adj", "spy_sma200", "spy_consec_below"]].to_dict(
        orient="index"
    )
    return cal, spy_map, s["date"].tolist()


def _build_price_lookup(
    panel_df: pd.DataFrame,
    spy_map: dict[pd.Timestamp, dict[str, Any]],
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> dict[tuple[pd.Timestamp, str], dict[str, float]]:
    has_sma100 = "sma100" in panel_df.columns
    has_sma200 = "sma200" in panel_df.columns
    use_cols = ["date", "ticker", "open_adj", "high_adj", "low_adj", "close_adj", "sma50", "atr14"]
    if has_sma100:
        use_cols.append("sma100")
    if has_sma200:
        use_cols.append("sma200")

    p = panel_df[use_cols].copy()
    p["date"] = pd.to_datetime(p["date"]).dt.normalize().astype("datetime64[ns]")
    p_sub = p[(p["date"] >= start_ts - pd.Timedelta(days=45)) & (p["date"] <= end_ts)]

    dates_arr = pd.DatetimeIndex(p_sub["date"]).to_pydatetime()
    dates_ts = [pd.Timestamp(d) for d in dates_arr]
    tickers = p_sub["ticker"].astype(str).tolist()
    opens = p_sub["open_adj"].to_numpy(dtype=float)
    highs = p_sub["high_adj"].to_numpy(dtype=float)
    lows = p_sub["low_adj"].to_numpy(dtype=float)
    closes = p_sub["close_adj"].to_numpy(dtype=float)
    sma50s = p_sub["sma50"].to_numpy(dtype=float)
    atrs = p_sub["atr14"].to_numpy(dtype=float)
    sma100s = p_sub["sma100"].to_numpy(dtype=float) if has_sma100 else np.full(len(p_sub), np.nan)
    sma200s = p_sub["sma200"].to_numpy(dtype=float) if has_sma200 else np.full(len(p_sub), np.nan)

    lookup: dict[tuple[pd.Timestamp, str], dict[str, float]] = {}
    for dt_ts, tk, o, h, l, c, s50, atr, s100, s200 in zip(
        dates_ts, tickers, opens, highs, lows, closes, sma50s, atrs, sma100s, sma200s
    ):
        lookup[(dt_ts, tk)] = {
            "open_adj": float(o),
            "high_adj": float(h),
            "low_adj": float(l),
            "close_adj": float(c),
            "sma50": float(s50) if np.isfinite(s50) else np.nan,
            "sma100": float(s100) if np.isfinite(s100) else np.nan,
            "sma200": float(s200) if np.isfinite(s200) else np.nan,
            "atr14": float(atr) if np.isfinite(atr) else np.nan,
        }

    # Include SPY bars so Core-Satellite / SPY Sweep pays identical slippage + commission rules
    for dt, row in spy_map.items():
        if start_ts - pd.Timedelta(days=45) <= dt <= end_ts:
            lookup[(dt, "SPY")] = {
                "open_adj": float(row["open_adj"]),
                "high_adj": float(row["high_adj"]),
                "low_adj": float(row["low_adj"]),
                "close_adj": float(row["close_adj"]),
                "sma50": np.nan,
                "sma100": np.nan,
                "sma200": float(row["spy_sma200"]) if np.isfinite(row["spy_sma200"]) else np.nan,
                "atr14": np.nan,
            }
    return lookup


def prepare_backtest_cache(
    panel_df: pd.DataFrame,
    spy_df: pd.DataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
) -> tuple[TradingCalendar, dict[pd.Timestamp, dict[str, Any]], list[pd.Timestamp], dict[tuple[pd.Timestamp, str], dict[str, float]]]:
    """Precompute TradingCalendar, SPY regime map, and price_lookup once for fast multi-run evaluation."""
    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()
    cal, spy_map, all_dates = _build_spy_map(spy_df)
    price_lookup = _build_price_lookup(panel_df, spy_map, start_ts, end_ts)
    return cal, spy_map, all_dates, price_lookup


def run_rebalance_backtest(
    panel_df: pd.DataFrame,
    spy_df: pd.DataFrame,
    target_weights_by_signal_date: dict[pd.Timestamp, dict[str, float]],
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    proactive_exit_df: pd.DataFrame | None = None,
    stop_loss_atr_mult: float | None = None,
    stop_loss_bounds: tuple[float, float] = (0.08, 0.15),
    signal_lag_days: int = 0,
    min_rebalance_delta: float = 0.015,
    initial_capital: float = INITIAL_CAPITAL,
    slippage_rate: float = SLIPPAGE_RATE,
    cached_env: tuple | None = None,
) -> dict[str, Any]:
    """Run scheduled target-weight portfolio backtest with T+1 Open fills, full friction, and proactive exits."""
    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()
    if cached_env is not None:
        cal, spy_map, all_dates, price_lookup = cached_env
    else:
        cal, spy_map, all_dates = _build_spy_map(spy_df)
        price_lookup = _build_price_lookup(panel_df, spy_map, start_ts, end_ts)

    sim_dates = [pd.Timestamp(d).normalize() for d in all_dates if start_ts <= pd.Timestamp(d).normalize() <= end_ts]
    if not sim_dates:
        raise ValueError(f"No trading dates in [{start_ts}, {end_ts}].")

    # Map scheduled rebalance signal dates -> T + 1 + signal_lag_days Open execution dates
    rebal_exec_map: dict[pd.Timestamp, tuple[pd.Timestamp, dict[str, float]]] = {}
    for sig_d, w_map in target_weights_by_signal_date.items():
        sig_ts = pd.Timestamp(sig_d).normalize()
        exec_d = cal.offset_trading_days(sig_ts, 1 + signal_lag_days)
        if exec_d is None:
            continue
        exec_ts = pd.Timestamp(exec_d).normalize()
        if start_ts <= exec_ts <= end_ts:
            rebal_exec_map[exec_ts] = (sig_ts, dict(w_map))

    # Map proactive daily exit signals (e.g., fresh Red-Flag fired on close of sig_date) -> T + 1 + lag Open
    proactive_exec_map: dict[pd.Timestamp, dict[str, str]] = {}
    if proactive_exit_df is not None and not proactive_exit_df.empty:
        pe = proactive_exit_df.copy()
        pe["date"] = pd.to_datetime(pe["date"]).dt.normalize().astype("datetime64[ns]")
        for row in pe.itertuples(index=False):
            exec_d = cal.offset_trading_days(row.date, 1 + signal_lag_days)
            if exec_d is None:
                continue
            exec_ts = pd.Timestamp(exec_d).normalize()
            if start_ts <= exec_ts <= end_ts:
                reason = str(getattr(row, "reason", "red_flag_exit"))
                proactive_exec_map.setdefault(exec_ts, {})[str(row.ticker)] = reason

    cash = float(initial_capital)
    holdings: dict[str, V2Holding] = {}
    trades: list[dict[str, Any]] = []
    equity_rows: list[dict[str, Any]] = []
    total_friction = 0.0
    total_traded_notional = 0.0
    red_flag_exits = 0
    stop_exits = 0
    spy_net_pnl = 0.0
    stock_net_pnl = 0.0

    def _sell_shares(pos: V2Holding, exit_date: pd.Timestamp, raw_px: float, sell_sh: float, reason: str) -> None:
        nonlocal cash, total_friction, total_traded_notional, red_flag_exits, stop_exits, spy_net_pnl, stock_net_pnl
        sell_sh = min(sell_sh, pos.shares)
        if sell_sh <= 1e-10:
            return
        frac = sell_sh / pos.shares
        net_fill_px = raw_px * (1.0 - slippage_rate)
        gross_proceeds = sell_sh * net_fill_px
        sell_comm = _calc_commission(sell_sh, gross_proceeds, is_sell=True)
        sell_slip = sell_sh * raw_px * slippage_rate
        net_proceeds = gross_proceeds - sell_comm
        cash += net_proceeds
        total_friction += sell_comm + sell_slip
        total_traded_notional += sell_sh * raw_px

        alloc_cost = pos.entry_cost * frac
        alloc_buy_comm = pos.buy_commission * frac
        alloc_buy_slip = pos.buy_slippage_cost * frac
        net_pnl = net_proceeds - alloc_cost
        net_ret = net_pnl / alloc_cost if alloc_cost > 0 else 0.0

        if "red_flag" in reason:
            red_flag_exits += 1
        elif "stop" in reason:
            stop_exits += 1
        if pos.ticker == "SPY":
            spy_net_pnl += net_pnl
        else:
            stock_net_pnl += net_pnl

        trades.append(
            {
                "ticker": pos.ticker,
                "signal_date": pos.signal_date,
                "entry_date": pos.entry_date,
                "exit_date": exit_date,
                "entry_price": pos.entry_price,
                "exit_price": net_fill_px,
                "shares": sell_sh,
                "entry_cost": alloc_cost,
                "net_proceeds": net_proceeds,
                "net_pnl": net_pnl,
                "net_ret": net_ret,
                "holding_days": pos.holding_days,
                "reason": reason,
                "friction_cost": alloc_buy_comm + alloc_buy_slip + sell_comm + sell_slip,
            }
        )
        pos.shares -= sell_sh
        pos.entry_cost -= alloc_cost
        pos.buy_commission -= alloc_buy_comm
        pos.buy_slippage_cost -= alloc_buy_slip

    def _buy_dollars(
        tk: str,
        buy_date: pd.Timestamp,
        sig_date: pd.Timestamp,
        raw_open: float,
        target_dollars: float,
        sig_bar: dict[str, float] | None,
    ) -> None:
        nonlocal cash, total_friction, total_traded_notional
        if target_dollars < 50.0 or cash <= 25.0 or raw_open <= 0:
            return
        fill_px = raw_open * (1.0 + slippage_rate)
        est_sh = target_dollars / fill_px
        comm = _calc_commission(est_sh, target_dollars, is_sell=False)
        if target_dollars + comm > cash:
            avail = cash - comm
            if avail < 50.0:
                return
            shares = avail / fill_px
            notional = shares * fill_px
            comm = _calc_commission(shares, notional, is_sell=False)
        else:
            shares = est_sh
            notional = shares * fill_px

        total_outlay = notional + comm
        if total_outlay > cash + 1e-9:
            shares = max(0.0, (cash - comm) / fill_px)
            notional = shares * fill_px
            total_outlay = notional + comm
        if shares <= 1e-10 or total_outlay <= 0:
            return

        cash = max(0.0, cash - total_outlay)
        buy_slip = shares * raw_open * slippage_rate
        total_friction += comm + buy_slip
        total_traded_notional += shares * raw_open

        stop_px: float | None = None
        if stop_loss_atr_mult is not None and tk != "SPY" and sig_bar is not None:
            atr_s = sig_bar["atr14"]
            c_s = sig_bar["close_adj"]
            if np.isfinite(atr_s) and c_s > 0:
                sl_pct = float(np.clip(stop_loss_atr_mult * atr_s / c_s, stop_loss_bounds[0], stop_loss_bounds[1]))
                stop_px = fill_px * (1.0 - sl_pct)

        if tk in holdings:
            pos = holdings[tk]
            new_tot_sh = pos.shares + shares
            pos.entry_cost += total_outlay
            pos.entry_price = pos.entry_cost / new_tot_sh
            pos.shares = new_tot_sh
            pos.buy_commission += comm
            pos.buy_slippage_cost += buy_slip
            if stop_px is not None:
                pos.stop_price = max(pos.stop_price or 0.0, stop_px)
        else:
            holdings[tk] = V2Holding(
                ticker=tk,
                entry_date=buy_date,
                entry_price=fill_px,
                shares=shares,
                entry_cost=total_outlay,
                buy_commission=comm,
                buy_slippage_cost=buy_slip,
                stop_price=stop_px,
                holding_days=1,
                signal_date=sig_date,
            )

    for today in sim_dates:
        # 1. Holding days + Proactive Red-Flag exits + Gap-safe hard stops at today's Open/Low
        day_proactive = proactive_exec_map.get(today, {})
        for tk in list(holdings.keys()):
            pos = holdings[tk]
            bar = price_lookup.get((today, tk))
            if bar is None:
                continue
            pos.holding_days += 1

            exit_reason = day_proactive.get(tk) or pos.pending_exit_reason
            if exit_reason is not None:
                _sell_shares(pos, today, bar["open_adj"], pos.shares, exit_reason)
                del holdings[tk]
                continue

            if pos.stop_price is not None:
                if bar["open_adj"] <= pos.stop_price:
                    _sell_shares(pos, today, bar["open_adj"], pos.shares, "hard_stop_gap")
                    del holdings[tk]
                    continue
                if bar["low_adj"] <= pos.stop_price:
                    _sell_shares(pos, today, pos.stop_price, pos.shares, "hard_stop_intraday")
                    del holdings[tk]
                    continue

        # 2. Scheduled Portfolio Rebalance at T+1 Open
        rebal_item = rebal_exec_map.get(today)
        if rebal_item is not None:
            sig_ts, target_w = rebal_item
            open_vals: dict[str, float] = {}
            equity_open = cash
            for tk, pos in holdings.items():
                b = price_lookup.get((today, tk))
                opx = b["open_adj"] if b is not None else pos.entry_price
                val = pos.shares * opx
                open_vals[tk] = val
                equity_open += val

            # First pass: full exits & meaningful trims
            for tk in list(holdings.keys()):
                pos = holdings[tk]
                b = price_lookup.get((today, tk))
                if b is None:
                    continue
                tw = float(target_w.get(tk, 0.0))
                cw = open_vals[tk] / equity_open if equity_open > 0 else 0.0
                if tw <= 1e-8:
                    _sell_shares(pos, today, b["open_adj"], pos.shares, "rebalance_exit")
                    del holdings[tk]
                elif cw - tw > min_rebalance_delta:
                    trim_dollars = (cw - tw) * equity_open
                    sell_sh = trim_dollars / b["open_adj"]
                    _sell_shares(pos, today, b["open_adj"], sell_sh, "rebalance_trim")
                    if pos.shares <= 1e-8:
                        del holdings[tk]

            # Recompute current equity & weights after sells so buys strictly respect cash
            open_vals_after: dict[str, float] = {}
            eq_after = cash
            for tk, pos in holdings.items():
                b = price_lookup.get((today, tk))
                opx = b["open_adj"] if b is not None else pos.entry_price
                val = pos.shares * opx
                open_vals_after[tk] = val
                eq_after += val

            buy_requests: list[tuple[str, float, float, dict[str, float] | None]] = []
            for tk, tw in target_w.items():
                if tw <= 1e-8:
                    continue
                b = price_lookup.get((today, tk))
                if b is None or b["open_adj"] <= 0:
                    continue
                cw = open_vals_after.get(tk, 0.0) / eq_after if eq_after > 0 else 0.0
                diff_w = tw - cw
                is_new = tk not in holdings
                if is_new or diff_w > min_rebalance_delta:
                    want_dollars = diff_w * eq_after
                    if want_dollars >= 50.0:
                        sig_b = price_lookup.get((sig_ts, tk))
                        buy_requests.append((tk, b["open_adj"], want_dollars, sig_b))

            total_want = sum(r[2] for r in buy_requests)
            avail_cash = cash * 0.996
            scale = min(1.0, avail_cash / total_want) if total_want > 0 else 0.0
            for tk, raw_op, want_d, sig_b in buy_requests:
                _buy_dollars(tk, today, sig_ts, raw_op, want_d * scale, sig_b)

        # 3. Entry-day intraday stop check + Close Mark-to-Market
        close_holdings_val = 0.0
        stock_val = 0.0
        spy_val = 0.0
        for tk in list(holdings.keys()):
            pos = holdings[tk]
            bar = price_lookup.get((today, tk))
            if bar is not None and pos.entry_date == today and pos.stop_price is not None:
                if bar["low_adj"] <= pos.stop_price:
                    _sell_shares(pos, today, pos.stop_price, pos.shares, "hard_stop_intraday")
                    del holdings[tk]
                    continue
            c_px = bar["close_adj"] if bar is not None else pos.entry_price
            v = pos.shares * c_px
            close_holdings_val += v
            if tk == "SPY":
                spy_val += v
            else:
                stock_val += v

        eq_close = cash + close_holdings_val
        equity_rows.append(
            {
                "date": today,
                "equity": eq_close,
                "cash": cash,
                "n_positions": len([k for k in holdings if k != "SPY"]),
                "stock_weight": stock_val / eq_close if eq_close > 0 else 0.0,
                "spy_weight": spy_val / eq_close if eq_close > 0 else 0.0,
                "equity_utilization": close_holdings_val / eq_close if eq_close > 0 else 0.0,
            }
        )

    eq_df = pd.DataFrame(equity_rows)
    trades_df = pd.DataFrame(trades)
    metrics = compute_performance_metrics(eq_df, trades_df, total_friction, total_traded_notional, initial_capital)
    # Include unrealized PnL of open positions at period end in sleeve attribution
    open_stock_pnl = sum(
        (price_lookup[(sim_dates[-1], tk)]["close_adj"] if (sim_dates[-1], tk) in price_lookup else p.entry_price)
        * p.shares
        - p.entry_cost
        for tk, p in holdings.items()
        if tk != "SPY"
    )
    open_spy_pnl = sum(
        (price_lookup[(sim_dates[-1], tk)]["close_adj"] if (sim_dates[-1], tk) in price_lookup else p.entry_price)
        * p.shares
        - p.entry_cost
        for tk, p in holdings.items()
        if tk == "SPY"
    )

    extra = {
        "avg_utilization": float(eq_df["equity_utilization"].mean()) if not eq_df.empty else 0.0,
        "avg_stock_weight": float(eq_df["stock_weight"].mean()) if not eq_df.empty else 0.0,
        "avg_spy_weight": float(eq_df["spy_weight"].mean()) if not eq_df.empty else 0.0,
        "avg_n_positions": float(eq_df["n_positions"].mean()) if not eq_df.empty else 0.0,
        "red_flag_exits": int(red_flag_exits),
        "stop_exits": int(stop_exits),
        "stock_sleeve_pnl": float(stock_net_pnl + open_stock_pnl),
        "spy_sweep_pnl": float(spy_net_pnl + open_spy_pnl),
    }
    return {"equity_curve": eq_df, "trades": trades_df, "metrics": metrics, "extra_stats": extra}


def run_event_backtest_v2(
    panel_df: pd.DataFrame,
    spy_df: pd.DataFrame,
    signals_df: pd.DataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    proactive_exit_df: pd.DataFrame | None = None,
    max_positions: int = 8,
    max_single_weight: float = 0.25,
    stop_atr_mult: float = 3.0,
    stop_bounds: tuple[float, float] = (0.10, 0.16),
    trend_exit_col: str = "sma100",
    use_spy_core_sweep: bool = False,
    signal_lag_days: int = 0,
    initial_capital: float = INITIAL_CAPITAL,
    slippage_rate: float = SLIPPAGE_RATE,
    cached_env: tuple | None = None,
) -> dict[str, Any]:
    """Refactored V2 catalyst-event engine (wide catastrophe stop, trend hold, Red-Flag exit, optional SPY sweep)."""
    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()
    if cached_env is not None:
        cal, spy_map, all_dates, price_lookup = cached_env
    else:
        cal, spy_map, all_dates = _build_spy_map(spy_df)
        price_lookup = _build_price_lookup(panel_df, spy_map, start_ts, end_ts)
    sim_dates = [pd.Timestamp(d).normalize() for d in all_dates if start_ts <= pd.Timestamp(d).normalize() <= end_ts]
    if not sim_dates:
        raise ValueError(f"No trading dates in [{start_ts}, {end_ts}].")

    exec_map: dict[pd.Timestamp, list[dict[str, Any]]] = {}
    if signals_df is not None and not signals_df.empty:
        sig = signals_df.copy()
        sig["date"] = pd.to_datetime(sig["date"]).dt.normalize().astype("datetime64[ns]")
        for row in sig.itertuples(index=False):
            exec_d = cal.offset_trading_days(row.date, 1 + signal_lag_days)
            if exec_d is None:
                continue
            exec_ts = pd.Timestamp(exec_d).normalize()
            if not (start_ts <= exec_ts <= end_ts):
                continue
            eff_d = cal.offset_trading_days(exec_ts, -1)
            eff_ts = pd.Timestamp(eff_d).normalize() if eff_d is not None else row.date
            exec_map.setdefault(exec_ts, []).append(
                {
                    "ticker": str(row.ticker),
                    "signal_date": row.date,
                    "effective_signal_date": eff_ts,
                    "score": float(getattr(row, "score", 1.0)),
                    "weight_mult": float(getattr(row, "weight_mult", 1.0)),
                }
            )
        for k in exec_map:
            exec_map[k].sort(key=lambda x: x["score"], reverse=True)

    proactive_exec_map: dict[pd.Timestamp, dict[str, str]] = {}
    if proactive_exit_df is not None and not proactive_exit_df.empty:
        pe = proactive_exit_df.copy()
        pe["date"] = pd.to_datetime(pe["date"]).dt.normalize().astype("datetime64[ns]")
        for row in pe.itertuples(index=False):
            exec_d = cal.offset_trading_days(row.date, 1 + signal_lag_days)
            if exec_d is None:
                continue
            exec_ts = pd.Timestamp(exec_d).normalize()
            if start_ts <= exec_ts <= end_ts:
                proactive_exec_map.setdefault(exec_ts, {})[str(row.ticker)] = str(getattr(row, "reason", "red_flag_exit"))

    cash = float(initial_capital)
    holdings: dict[str, V2Holding] = {}
    spy_pos: V2Holding | None = None
    trades: list[dict[str, Any]] = []
    equity_rows: list[dict[str, Any]] = []
    total_friction = 0.0
    total_traded_notional = 0.0
    stock_realized_pnl = 0.0
    spy_realized_pnl = 0.0
    red_flag_exits = 0
    stop_exits = 0

    def _sell_holding(pos: V2Holding, exit_date: pd.Timestamp, raw_px: float, sell_sh: float, reason: str) -> None:
        nonlocal cash, total_friction, total_traded_notional, stock_realized_pnl, spy_realized_pnl, red_flag_exits, stop_exits
        sell_sh = min(sell_sh, pos.shares)
        if sell_sh <= 1e-10:
            return
        frac = sell_sh / pos.shares
        net_fill_px = raw_px * (1.0 - slippage_rate)
        gross_proceeds = sell_sh * net_fill_px
        sell_comm = _calc_commission(sell_sh, gross_proceeds, is_sell=True)
        sell_slip = sell_sh * raw_px * slippage_rate
        net_proceeds = gross_proceeds - sell_comm
        cash += net_proceeds
        total_friction += sell_comm + sell_slip
        total_traded_notional += sell_sh * raw_px

        alloc_cost = pos.entry_cost * frac
        alloc_bc = pos.buy_commission * frac
        alloc_bs = pos.buy_slippage_cost * frac
        net_pnl = net_proceeds - alloc_cost
        net_ret = net_pnl / alloc_cost if alloc_cost > 0 else 0.0
        if "red_flag" in reason:
            red_flag_exits += 1
        elif "stop" in reason:
            stop_exits += 1
        if pos.ticker == "SPY":
            spy_realized_pnl += net_pnl
        else:
            stock_realized_pnl += net_pnl

        trades.append(
            {
                "ticker": pos.ticker,
                "signal_date": pos.signal_date,
                "entry_date": pos.entry_date,
                "exit_date": exit_date,
                "entry_price": pos.entry_price,
                "exit_price": net_fill_px,
                "shares": sell_sh,
                "entry_cost": alloc_cost,
                "net_proceeds": net_proceeds,
                "net_pnl": net_pnl,
                "net_ret": net_ret,
                "holding_days": pos.holding_days,
                "reason": reason,
                "friction_cost": alloc_bc + alloc_bs + sell_comm + sell_slip,
            }
        )
        pos.shares -= sell_sh
        pos.entry_cost -= alloc_cost
        pos.buy_commission -= alloc_bc
        pos.buy_slippage_cost -= alloc_bs

    def _buy_spy(buy_date: pd.Timestamp, raw_open: float, dollars: float) -> None:
        nonlocal cash, spy_pos, total_friction, total_traded_notional
        if dollars < 150.0 or cash <= 25.0 or raw_open <= 0:
            return
        fill_px = raw_open * (1.0 + slippage_rate)
        est_sh = dollars / fill_px
        comm = _calc_commission(est_sh, dollars, is_sell=False)
        avail = min(dollars, max(0.0, cash - comm))
        if avail < 150.0:
            return
        shares = avail / fill_px
        notional = shares * fill_px
        comm = _calc_commission(shares, notional, is_sell=False)
        outlay = notional + comm
        if outlay > cash + 1e-9:
            shares = max(0.0, (cash - comm) / fill_px)
            notional = shares * fill_px
            outlay = notional + comm
        if shares <= 1e-10 or outlay <= 0:
            return
        cash = max(0.0, cash - outlay)
        buy_slip = shares * raw_open * slippage_rate
        total_friction += comm + buy_slip
        total_traded_notional += shares * raw_open
        if spy_pos is None:
            spy_pos = V2Holding(
                ticker="SPY",
                entry_date=buy_date,
                entry_price=fill_px,
                shares=shares,
                entry_cost=outlay,
                buy_commission=comm,
                buy_slippage_cost=buy_slip,
                holding_days=1,
            )
        else:
            tot_sh = spy_pos.shares + shares
            spy_pos.entry_cost += outlay
            spy_pos.entry_price = spy_pos.entry_cost / tot_sh
            spy_pos.shares = tot_sh
            spy_pos.buy_commission += comm
            spy_pos.buy_slippage_cost += buy_slip

    base_slot = 1.0 / max_positions
    for today in sim_dates:
        # 1. Exits & hard stops
        day_proactive = proactive_exec_map.get(today, {})
        for tk in list(holdings.keys()):
            pos = holdings[tk]
            bar = price_lookup.get((today, tk))
            if bar is None:
                continue
            pos.holding_days += 1
            reason = pos.pending_exit_reason or day_proactive.get(tk)
            if reason is not None:
                _sell_holding(pos, today, bar["open_adj"], pos.shares, reason)
                del holdings[tk]
                continue
            if pos.stop_price is not None:
                if bar["open_adj"] <= pos.stop_price:
                    _sell_holding(pos, today, bar["open_adj"], pos.shares, "hard_stop_gap")
                    del holdings[tk]
                    continue
                if bar["low_adj"] <= pos.stop_price:
                    _sell_holding(pos, today, pos.stop_price, pos.shares, "hard_stop_intraday")
                    del holdings[tk]
                    continue

        if spy_pos is not None:
            spy_pos.holding_days += 1
            if spy_pos.pending_exit_reason is not None:
                sb = price_lookup.get((today, "SPY"))
                if sb is not None:
                    _sell_holding(spy_pos, today, sb["open_adj"], spy_pos.shares, spy_pos.pending_exit_reason)
                    spy_pos = None

        # 2. Entries at T+1 Open (funding from SPY core sweep first if enabled and cash low)
        day_cands = exec_map.get(today, [])
        if day_cands and len(holdings) < max_positions:
            spy_bar_today = price_lookup.get((today, "SPY"))
            open_eq = cash + (spy_pos.shares * spy_bar_today["open_adj"] if (spy_pos and spy_bar_today) else 0.0)
            for tk, pos in holdings.items():
                b = price_lookup.get((today, tk))
                open_eq += pos.shares * (b["open_adj"] if b else pos.entry_price)

            for cand in day_cands:
                if len(holdings) >= max_positions:
                    break
                tk = cand["ticker"]
                if tk in holdings:
                    continue
                spy_sig = spy_map.get(cand["effective_signal_date"])
                if spy_sig is not None and np.isfinite(spy_sig["spy_sma200"]):
                    if spy_sig["close_adj"] < spy_sig["spy_sma200"]:
                        continue
                bar = price_lookup.get((today, tk))
                sig_bar = price_lookup.get((cand["signal_date"], tk))
                if bar is None or sig_bar is None or bar["open_adj"] <= 0:
                    continue
                atr_s = sig_bar["atr14"]
                c_s = sig_bar["close_adj"]
                if not (np.isfinite(atr_s) and c_s > 0):
                    continue

                tw = min(max_single_weight, base_slot * cand["weight_mult"])
                want_dollars = open_eq * tw
                if want_dollars > cash * 0.99 and spy_pos is not None and spy_bar_today is not None:
                    # Liquidate needed portion of SPY core sweep at today's Open
                    need = want_dollars * 1.005 - cash
                    sh_sell = min(spy_pos.shares, need / (spy_bar_today["open_adj"] * (1.0 - slippage_rate)))
                    _sell_holding(spy_pos, today, spy_bar_today["open_adj"], sh_sell, "spy_sweep_fund_stock")
                    if spy_pos.shares <= 1e-8:
                        spy_pos = None

                avail_buy = min(want_dollars, cash * 0.992)
                if avail_buy < 100.0:
                    continue
                fill_px = bar["open_adj"] * (1.0 + slippage_rate)
                est_sh = avail_buy / fill_px
                comm = _calc_commission(est_sh, avail_buy, is_sell=False)
                if avail_buy + comm > cash:
                    avail_buy = max(0.0, cash - comm)
                    if avail_buy < 100.0:
                        continue
                    shares = avail_buy / fill_px
                    notional = shares * fill_px
                    comm = _calc_commission(shares, notional, is_sell=False)
                else:
                    shares = est_sh
                    notional = shares * fill_px
                outlay = notional + comm
                if outlay > cash + 1e-9:
                    shares = max(0.0, (cash - comm) / fill_px)
                    notional = shares * fill_px
                    outlay = notional + comm
                if shares <= 1e-10 or outlay <= 0:
                    continue

                cash = max(0.0, cash - outlay)
                buy_slip = shares * bar["open_adj"] * slippage_rate
                total_friction += comm + buy_slip
                total_traded_notional += shares * bar["open_adj"]
                sl_pct = float(np.clip(stop_atr_mult * atr_s / c_s, stop_bounds[0], stop_bounds[1]))
                holdings[tk] = V2Holding(
                    ticker=tk,
                    entry_date=today,
                    entry_price=fill_px,
                    shares=shares,
                    entry_cost=outlay,
                    buy_commission=comm,
                    buy_slippage_cost=buy_slip,
                    stop_price=fill_px * (1.0 - sl_pct),
                    holding_days=1,
                    signal_date=cand["signal_date"],
                    signal_score=cand["score"],
                )

        # Optional SPY sweep of excess idle cash when lagged prior close SPY > SMA200 (respecting signal_lag_days)
        if use_spy_core_sweep:
            lag_ref_d = cal.offset_trading_days(today, -(1 + signal_lag_days))
            spy_ref = spy_map.get(pd.Timestamp(lag_ref_d).normalize()) if lag_ref_d is not None else None
            spy_b_today = price_lookup.get((today, "SPY"))
            eq_approx = cash + (spy_pos.shares * spy_b_today["open_adj"] if (spy_pos and spy_b_today) else 0.0)
            for tk, pos in holdings.items():
                b = price_lookup.get((today, tk))
                eq_approx += pos.shares * (b["open_adj"] if b else pos.entry_price)
            if (
                spy_ref is not None
                and spy_b_today is not None
                and np.isfinite(spy_ref["spy_sma200"])
                and spy_ref["close_adj"] > spy_ref["spy_sma200"]
                and int(spy_ref["spy_consec_below"]) == 0
                and cash > max(300.0, 0.12 * eq_approx)
            ):
                _buy_spy(today, spy_b_today["open_adj"], cash - 0.03 * eq_approx)

        # 3. Close evaluation
        is_week_end = cal.is_week_last_trading_day(today)
        spy_today = spy_map.get(today)
        bear_trigger = (
            spy_today is not None and int(spy_today.get("spy_consec_below", 0)) >= BEAR_SWITCH_CONSECUTIVE_DAYS
        )
        stock_val = 0.0
        for tk in list(holdings.keys()):
            pos = holdings[tk]
            bar = price_lookup.get((today, tk))
            if bar is not None and pos.entry_date == today and pos.stop_price is not None and bar["low_adj"] <= pos.stop_price:
                _sell_holding(pos, today, pos.stop_price, pos.shares, "hard_stop_intraday")
                del holdings[tk]
                continue
            c_px = bar["close_adj"] if bar is not None else pos.entry_price
            stock_val += pos.shares * c_px
            if bar is None or pos.pending_exit_reason is not None:
                continue
            unrealized = c_px / pos.entry_price - 1.0
            if not pos.winner_lock and unrealized >= 0.15:
                pos.winner_lock = True
                pos.stop_price = max(pos.stop_price or 0.0, pos.entry_price * 1.01)
            tr_ma = bar.get(trend_exit_col, np.nan)
            if is_week_end and np.isfinite(tr_ma) and c_px < tr_ma and pos.holding_days >= 10:
                pos.pending_exit_reason = f"weekly_trend_{trend_exit_col}"
            elif bear_trigger and not pos.winner_lock:
                pos.pending_exit_reason = "spy_bear_switch"

        spy_val = 0.0
        if spy_pos is not None:
            sb = price_lookup.get((today, "SPY"))
            spy_val = spy_pos.shares * (sb["close_adj"] if sb else spy_pos.entry_price)
            if bear_trigger and spy_pos.pending_exit_reason is None:
                spy_pos.pending_exit_reason = "spy_bear_switch"

        tot_eq = cash + stock_val + spy_val
        equity_rows.append(
            {
                "date": today,
                "equity": tot_eq,
                "cash": cash,
                "n_positions": len(holdings),
                "stock_weight": stock_val / tot_eq if tot_eq > 0 else 0.0,
                "spy_weight": spy_val / tot_eq if tot_eq > 0 else 0.0,
                "equity_utilization": (stock_val + spy_val) / tot_eq if tot_eq > 0 else 0.0,
            }
        )

    eq_df = pd.DataFrame(equity_rows)
    trades_df = pd.DataFrame(trades)
    metrics = compute_performance_metrics(eq_df, trades_df, total_friction, total_traded_notional, initial_capital)

    open_stock_pnl = sum(
        (price_lookup[(sim_dates[-1], tk)]["close_adj"] if (sim_dates[-1], tk) in price_lookup else p.entry_price)
        * p.shares
        - p.entry_cost
        for tk, p in holdings.items()
    )
    open_spy_pnl = 0.0
    if spy_pos is not None:
        sb_last = price_lookup.get((sim_dates[-1], "SPY"))
        open_spy_pnl = (sb_last["close_adj"] if sb_last else spy_pos.entry_price) * spy_pos.shares - spy_pos.entry_cost

    extra = {
        "avg_utilization": float(eq_df["equity_utilization"].mean()) if not eq_df.empty else 0.0,
        "avg_stock_weight": float(eq_df["stock_weight"].mean()) if not eq_df.empty else 0.0,
        "avg_spy_weight": float(eq_df["spy_weight"].mean()) if not eq_df.empty else 0.0,
        "avg_n_positions": float(eq_df["n_positions"].mean()) if not eq_df.empty else 0.0,
        "red_flag_exits": int(red_flag_exits),
        "stop_exits": int(stop_exits),
        "stock_sleeve_pnl": float(stock_realized_pnl + open_stock_pnl),
        "spy_sweep_pnl": float(spy_realized_pnl + open_spy_pnl),
    }
    return {"equity_curve": eq_df, "trades": trades_df, "metrics": metrics, "extra_stats": extra}
