"""L3: Cash-only Long-Only asymmetric rule-based backtester with realistic friction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    BASE_SLOT_WEIGHT,
    BEAR_SWITCH_CONSECUTIVE_DAYS,
    INITIAL_CAPITAL,
    MAX_POSITIONS,
    MAX_POSITION_WEIGHT,
    SLIPPAGE_RATE,
    TIME_STOP_DAYS,
    WINNER_LOCK_PCT,
)
from src.utils.calendar import TradingCalendar


@dataclass
class Position:
    ticker: str
    entry_date: pd.Timestamp
    entry_price: float  # effective fill price incl. buy slippage
    shares: float
    entry_cost: float  # total buy cash outlay incl. slippage & commission
    buy_commission: float
    buy_slippage_cost: float
    stop_price: float
    winner_lock: bool = False
    holding_days: int = 0
    pending_exit_reason: str | None = None
    signal_prob: float = 0.5
    signal_date: pd.Timestamp | None = None


def _calc_commission(shares: float, notional: float, is_sell: bool) -> float:
    base_comm = min(0.01 * notional, max(1.00, 0.005 * shares))
    sec_fee = 0.0000278 * notional if is_sell else 0.0
    return float(base_comm + sec_fee)


def compute_performance_metrics(
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    total_friction: float,
    total_traded_notional: float,
    initial_capital: float = INITIAL_CAPITAL,
) -> dict[str, Any]:
    """Compute all 14 required Pure OOS metrics cleanly."""
    eq = equity_df.sort_values("date").reset_index(drop=True)
    if eq.empty:
        return {}

    vals = eq["equity"].to_numpy(dtype=float)
    dates = pd.to_datetime(eq["date"])
    n_days = len(vals)
    final_equity = float(vals[-1])
    total_ret = final_equity / initial_capital - 1.0
    years = max((dates.iloc[-1] - dates.iloc[0]).days / 365.25, 1.0 / 252.0)
    cagr = (final_equity / initial_capital) ** (1.0 / years) - 1.0 if final_equity > 0 else -1.0

    # Prepend initial capital for day-1 return calculation
    prev_vals = np.concatenate([[initial_capital], vals[:-1]])
    daily_rets = vals / prev_vals - 1.0

    ann_vol = float(np.std(daily_rets, ddof=1) * np.sqrt(252.0)) if n_days > 1 else 0.0
    mean_ret_ann = float(np.mean(daily_rets) * 252.0)
    sharpe = mean_ret_ann / ann_vol if ann_vol > 1e-12 else 0.0

    downside = np.minimum(daily_rets, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2)) * np.sqrt(252.0))
    sortino = mean_ret_ann / downside_dev if downside_dev > 1e-12 else 0.0

    running_max = np.maximum.accumulate(np.concatenate([[initial_capital], vals]))[1:]
    drawdowns = vals / running_max - 1.0
    mdd = float(np.min(drawdowns))
    calmar = cagr / abs(mdd) if abs(mdd) > 1e-12 else 0.0

    if trades_df is not None and not trades_df.empty:
        n_trades = int(len(trades_df))
        wins = trades_df[trades_df["net_pnl"] > 0]
        losses = trades_df[trades_df["net_pnl"] <= 0]
        win_rate = float(len(wins) / n_trades)
        avg_win = float(wins["net_ret"].mean()) if not wins.empty else 0.0
        avg_loss = float(abs(losses["net_ret"].mean())) if not losses.empty else 0.0
        profit_loss_ratio = (avg_win / avg_loss) if avg_loss > 1e-9 else (10.0 if avg_win > 0 else 0.0)
        avg_hold_days = float(trades_df["holding_days"].mean())
    else:
        n_trades = 0
        win_rate = 0.0
        profit_loss_ratio = 0.0
        avg_hold_days = 0.0

    avg_equity = float(np.mean(vals)) if len(vals) else initial_capital
    ann_turnover = float((total_traded_notional / 2.0) / avg_equity / years) if avg_equity > 0 else 0.0

    return {
        "final_equity": final_equity,
        "total_return": total_ret,
        "cagr": cagr,
        "volatility": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "mdd": mdd,
        "calmar": calmar,
        "win_rate": win_rate,
        "profit_loss_ratio": profit_loss_ratio,
        "trade_count": n_trades,
        "avg_holding_days": avg_hold_days,
        "annual_turnover": ann_turnover,
        "total_friction_cost": float(total_friction),
    }


def run_spy_buy_and_hold(
    spy_df: pd.DataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    initial_capital: float = INITIAL_CAPITAL,
    slippage_rate: float = SLIPPAGE_RATE,
) -> dict[str, Any]:
    """Simulate realistic SPY Buy & Hold starting at first OOS day's Open with slippage & commission."""
    s = spy_df.copy()
    s["date"] = pd.to_datetime(s["date"]).dt.normalize().astype("datetime64[ns]")
    s = s[(s["date"] >= pd.Timestamp(start_date)) & (s["date"] <= pd.Timestamp(end_date))].sort_values("date").reset_index(drop=True)
    if s.empty:
        raise ValueError("SPY slice empty for buy and hold.")

    buy_px = float(s.iloc[0]["open_adj"]) * (1.0 + slippage_rate)
    # Solve shares accounting for $1 minimum / $0.005 per-share commission
    est_shares = initial_capital / buy_px
    comm = _calc_commission(est_shares, initial_capital, is_sell=False)
    shares = (initial_capital - comm) / buy_px
    slip_cost = shares * float(s.iloc[0]["open_adj"]) * slippage_rate
    total_friction = comm + slip_cost
    traded_notional = shares * buy_px

    eq_df = pd.DataFrame(
        {
            "date": s["date"],
            "equity": shares * s["close_adj"].astype(float),
            "cash": 0.0,
            "n_positions": 1,
        }
    )
    end_ret = float(s.iloc[-1]["close_adj"]) / buy_px - 1.0
    fake_trade = pd.DataFrame(
        [
            {
                "ticker": "SPY",
                "entry_date": s.iloc[0]["date"],
                "exit_date": s.iloc[-1]["date"],
                "net_pnl": float(eq_df.iloc[-1]["equity"] - initial_capital),
                "net_ret": end_ret,
                "holding_days": len(s),
                "reason": "buy_and_hold",
            }
        ]
    )
    metrics = compute_performance_metrics(eq_df, fake_trade, total_friction, traded_notional, initial_capital)
    return {"equity_curve": eq_df, "trades": fake_trade, "metrics": metrics}


def run_backtest(
    panel_df: pd.DataFrame,
    spy_df: pd.DataFrame,
    signals_df: pd.DataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    use_ml_sizing: bool = True,
    p_thresh: float = 0.50,
    initial_capital: float = INITIAL_CAPITAL,
    slippage_rate: float = SLIPPAGE_RATE,
    signal_lag_days: int = 0,
    bear_exit_all: bool = False,
) -> dict[str, Any]:
    """Run daily cash-only Long-Only backtest with next-day open entry & asymmetric rule exits.

    `signals_df` must contain columns: `ticker`, `date` (signal close date), `score` (priority),
    and optionally `prob` (calibrated probability for ML arms).
    If `signal_lag_days > 0`, signals detected at close of day `t` are shifted forward by
    `signal_lag_days` trading days before queuing T+1 Open entry (for anti-leakage stress tests).
    """
    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()

    p = panel_df.copy()
    p["date"] = pd.to_datetime(p["date"]).dt.normalize().astype("datetime64[ns]")
    # Keep 200+ prior days if needed? We only simulate [start_ts, end_ts], signal_date can be 1 day earlier
    s_spy = spy_df.copy()
    s_spy["date"] = pd.to_datetime(s_spy["date"]).dt.normalize().astype("datetime64[ns]")
    s_spy = s_spy.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    cal = TradingCalendar(s_spy["date"])

    # Compute SPY regime cleanly on full SPY history (purely causal)
    s_spy["spy_sma200"] = s_spy["close_adj"].rolling(200, min_periods=200).mean()
    below = (s_spy["close_adj"] < s_spy["spy_sma200"]).fillna(False).to_numpy()
    consec = np.zeros(len(s_spy), dtype=int)
    c_cnt = 0
    for i, b in enumerate(below):
        c_cnt = c_cnt + 1 if b else 0
        consec[i] = c_cnt
    s_spy["spy_consec_below"] = consec
    spy_map = s_spy.set_index("date")[["close_adj", "spy_sma200", "spy_consec_below"]].to_dict(orient="index")

    sim_dates = s_spy[(s_spy["date"] >= start_ts) & (s_spy["date"] <= end_ts)]["date"].tolist()
    if not sim_dates:
        raise ValueError(f"No trading dates in [{start_ts}, {end_ts}].")

    # Index panel prices by (date, ticker)
    p_sub = p[(p["date"] >= start_ts - pd.Timedelta(days=30)) & (p["date"] <= end_ts)].copy()
    price_lookup: dict[tuple[pd.Timestamp, str], dict[str, float]] = {}
    for row in p_sub.itertuples(index=False):
        price_lookup[(row.date, row.ticker)] = {
            "open_adj": float(row.open_adj),
            "high_adj": float(row.high_adj),
            "low_adj": float(row.low_adj),
            "close_adj": float(row.close_adj),
            "sma50": float(row.sma50) if np.isfinite(row.sma50) else np.nan,
            "atr14": float(row.atr14) if np.isfinite(row.atr14) else np.nan,
        }

    # Build causal signal map keyed by execution_date (signal_date + 1 + signal_lag_days trading days)
    sig = signals_df.copy()
    if not sig.empty:
        sig["date"] = pd.to_datetime(sig["date"]).dt.normalize().astype("datetime64[ns]")
        if use_ml_sizing and "prob" in sig.columns:
            if "fold_thresh" in sig.columns:
                sig = sig[sig["prob"] >= sig["fold_thresh"]].copy()
            else:
                sig = sig[sig["prob"] >= p_thresh].copy()

        exec_map: dict[pd.Timestamp, list[dict[str, Any]]] = {}
        for row in sig.itertuples(index=False):
            exec_d = cal.offset_trading_days(row.date, 1 + signal_lag_days)
            if exec_d is None:
                continue
            exec_ts = pd.Timestamp(exec_d)
            if not (start_ts <= exec_ts <= end_ts):
                continue
            # Also confirm SPY regime on the effective signal close day (exec_ts - 1 trading day)
            eff_sig_d = cal.offset_trading_days(exec_ts, -1)
            eff_sig_ts = pd.Timestamp(eff_sig_d) if eff_sig_d is not None else row.date
            exec_map.setdefault(exec_ts, []).append(
                {
                    "ticker": row.ticker,
                    "signal_date": row.date,
                    "effective_signal_date": eff_sig_ts,
                    "score": float(getattr(row, "score", getattr(row, "prob", 1.0))),
                    "prob": float(getattr(row, "prob", 0.5)),
                    "fold_thresh": float(getattr(row, "fold_thresh", p_thresh)),
                }
            )
        for k in exec_map:
            exec_map[k].sort(key=lambda x: x["score"], reverse=True)
    else:
        exec_map = {}

    cash = float(initial_capital)
    positions: dict[str, Position] = {}
    trades: list[dict[str, Any]] = []
    equity_rows: list[dict[str, Any]] = []
    total_friction = 0.0
    total_traded_notional = 0.0

    def _close_position(
        pos: Position,
        exit_date: pd.Timestamp,
        raw_fill_px: float,
        reason: str,
    ) -> None:
        nonlocal cash, total_friction, total_traded_notional
        net_fill_px = raw_fill_px * (1.0 - slippage_rate)
        gross_proceeds = pos.shares * net_fill_px
        sell_comm = _calc_commission(pos.shares, gross_proceeds, is_sell=True)
        sell_slip = pos.shares * raw_fill_px * slippage_rate
        net_proceeds = gross_proceeds - sell_comm
        cash += net_proceeds
        total_friction += sell_comm + sell_slip
        total_traded_notional += pos.shares * raw_fill_px

        net_pnl = net_proceeds - pos.entry_cost
        net_ret = net_pnl / pos.entry_cost if pos.entry_cost > 0 else 0.0
        trades.append(
            {
                "ticker": pos.ticker,
                "signal_date": pos.signal_date,
                "entry_date": pos.entry_date,
                "exit_date": exit_date,
                "entry_price": pos.entry_price,
                "exit_price": net_fill_px,
                "shares": pos.shares,
                "entry_cost": pos.entry_cost,
                "net_proceeds": net_proceeds,
                "net_pnl": net_pnl,
                "net_ret": net_ret,
                "holding_days": pos.holding_days,
                "winner_lock": pos.winner_lock,
                "signal_prob": pos.signal_prob,
                "reason": reason,
                "friction_cost": pos.buy_commission + pos.buy_slippage_cost + sell_comm + sell_slip,
            }
        )

    for d_idx, today in enumerate(sim_dates):
        # 1. Execute queued next-day-open exits from previous close
        for tk in list(positions.keys()):
            pos = positions[tk]
            bar = price_lookup.get((today, tk))
            if bar is None:
                continue
            pos.holding_days += 1
            if pos.pending_exit_reason is not None:
                _close_position(pos, today, bar["open_adj"], pos.pending_exit_reason)
                del positions[tk]
                continue

            # 2. Check Hard Stop-Loss on today's Open (gap-through) then Low (intraday)
            if bar["open_adj"] <= pos.stop_price:
                _close_position(pos, today, bar["open_adj"], "hard_stop_gap")
                del positions[tk]
                continue
            if bar["low_adj"] <= pos.stop_price:
                _close_position(pos, today, pos.stop_price, "hard_stop_intraday")
                del positions[tk]
                continue

        # 3. Execute queued T+1 Open entries (only if SPY was above SMA200 at yesterday's close)
        day_candidates = exec_map.get(today, [])
        if day_candidates and len(positions) < MAX_POSITIONS:
            # Estimate current equity at today's open (cash + open value of existing holdings)
            open_holdings_val = 0.0
            for tk, pos in positions.items():
                b = price_lookup.get((today, tk))
                open_holdings_val += pos.shares * (b["open_adj"] if b else pos.entry_price)
            equity_at_open = cash + open_holdings_val

            for cand in day_candidates:
                if len(positions) >= MAX_POSITIONS or cash <= 25.0:
                    break
                tk = cand["ticker"]
                if tk in positions:
                    continue
                # Check SPY bear switch as of effective signal close
                eff_sig_ts = cand["effective_signal_date"]
                spy_sig = spy_map.get(eff_sig_ts)
                if spy_sig is not None and np.isfinite(spy_sig["spy_sma200"]):
                    if spy_sig["close_adj"] < spy_sig["spy_sma200"]:
                        continue

                bar = price_lookup.get((today, tk))
                sig_bar = price_lookup.get((cand["signal_date"], tk))
                if bar is None or sig_bar is None:
                    continue
                atr_sig = sig_bar["atr14"]
                c_sig = sig_bar["close_adj"]
                if not (np.isfinite(atr_sig) and c_sig > 0):
                    continue

                if use_ml_sizing:
                    t0 = float(cand.get("fold_thresh", p_thresh))
                    denom = max(0.72 - t0, 0.15)
                    mult = float(np.clip(0.75 + 0.85 * (cand["prob"] - t0) / denom, 0.70, 1.60))
                    target_w = min(MAX_POSITION_WEIGHT, BASE_SLOT_WEIGHT * mult)
                else:
                    target_w = BASE_SLOT_WEIGHT

                target_dollars = min(equity_at_open * target_w, cash * 0.995)
                if target_dollars < 100.0:
                    continue

                raw_open = bar["open_adj"]
                fill_px = raw_open * (1.0 + slippage_rate)
                est_shares = target_dollars / fill_px
                comm = _calc_commission(est_shares, target_dollars, is_sell=False)
                if target_dollars + comm > cash:
                    avail = cash - comm
                    if avail < 100.0:
                        continue
                    shares = avail / fill_px
                    notional = shares * fill_px
                    comm = _calc_commission(shares, notional, is_sell=False)
                else:
                    shares = est_shares
                    notional = shares * fill_px

                total_outlay = notional + comm
                if total_outlay > cash + 1e-9:
                    shares = max(0.0, (cash - comm) / fill_px)
                    notional = shares * fill_px
                    total_outlay = notional + comm
                if shares <= 0 or total_outlay <= 0:
                    continue

                cash = max(0.0, cash - total_outlay)
                buy_slip = shares * raw_open * slippage_rate
                total_friction += comm + buy_slip
                total_traded_notional += shares * raw_open

                sl_pct = float(np.clip(2.0 * atr_sig / c_sig, 0.06, 0.10))
                stop_px = fill_px * (1.0 - sl_pct)

                positions[tk] = Position(
                    ticker=tk,
                    entry_date=today,
                    entry_price=fill_px,
                    shares=shares,
                    entry_cost=total_outlay,
                    buy_commission=comm,
                    buy_slippage_cost=buy_slip,
                    stop_price=stop_px,
                    winner_lock=False,
                    holding_days=1,
                    signal_prob=cand["prob"],
                    signal_date=cand["signal_date"],
                )

        # 4. Close-of-day evaluation: Entry-day intraday stop, Winner-Lock, Weekly SMA50, Time-Stop, SPY Bear Switch
        is_week_end = cal.is_week_last_trading_day(today)
        spy_today = spy_map.get(today)
        bear_trigger = (
            spy_today is not None
            and int(spy_today.get("spy_consec_below", 0)) >= BEAR_SWITCH_CONSECUTIVE_DAYS
        )

        close_holdings_val = 0.0
        for tk in list(positions.keys()):
            pos = positions[tk]
            bar = price_lookup.get((today, tk))
            if bar is not None and pos.entry_date == today and bar["low_adj"] <= pos.stop_price:
                _close_position(pos, today, pos.stop_price, "hard_stop_intraday")
                del positions[tk]
                continue

            c_px = bar["close_adj"] if bar else pos.entry_price
            close_holdings_val += pos.shares * c_px

            if bar is None or pos.pending_exit_reason is not None:
                continue

            unrealized = (c_px / pos.entry_price) - 1.0
            if not pos.winner_lock and unrealized >= WINNER_LOCK_PCT:
                pos.winner_lock = True
                pos.stop_price = max(pos.stop_price, pos.entry_price * 1.02)

            sma50_today = bar["sma50"]
            if pos.winner_lock:
                if is_week_end and np.isfinite(sma50_today) and c_px < sma50_today:
                    pos.pending_exit_reason = "winner_lock_sma50_weekly"
                elif bear_exit_all and bear_trigger:
                    pos.pending_exit_reason = "spy_bear_switch"
            else:
                if bear_trigger:
                    pos.pending_exit_reason = "spy_bear_switch"
                elif pos.holding_days >= TIME_STOP_DAYS:
                    # Stale-only time stop: exit stalled trades (<+3%) or broken trend (<SMA50); let +3%..+14% winners reach Winner-Lock
                    if unrealized < 0.03 or (np.isfinite(sma50_today) and c_px < sma50_today):
                        pos.pending_exit_reason = "time_stop_30d"

        equity_rows.append(
            {
                "date": today,
                "equity": cash + close_holdings_val,
                "cash": cash,
                "n_positions": len(positions),
            }
        )

    eq_df = pd.DataFrame(equity_rows)
    trades_df = pd.DataFrame(trades)
    metrics = compute_performance_metrics(eq_df, trades_df, total_friction, total_traded_notional, initial_capital)
    return {"equity_curve": eq_df, "trades": trades_df, "metrics": metrics}
