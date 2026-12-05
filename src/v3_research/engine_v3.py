"""V3 daily concentrated long-only engine (cash only, fractional shares, no leverage).

Timing: signals/exits decided at close of day i execute at open of day i+1+lag.
Stops: initial stop checked intraday; gap-through fills at open, touch fills at stop price.
Trail/exit rules (close-based) are queued for next open. Winners are never trimmed by rebalancing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.v3_research.features_v3 import Panel

SLIP = 0.0010


def commission(shares: float, notional: float) -> float:
    return min(0.01 * notional, max(1.0, 0.005 * shares))


@dataclass
class Cfg:
    capital: float = 5000.0
    max_pos: int = 4
    risk_per_trade: float = 0.02      # fraction of equity risked to initial stop
    max_weight: float = 0.35          # per-position cap at entry (fraction of equity)
    stop_pct: float = 0.08            # initial stop distance (fraction), or ATR based
    stop_atr: float | None = None     # if set: stop distance = stop_atr * ATR14 (clipped 5%-15%)
    trail: str = "sma"                # 'sma' | 'atr' | 'none'
    trail_n: int = 20                 # SMA window (10/20/50)
    trail_confirm: int = 1            # consecutive closes below SMA required
    chand_atr: float = 3.5            # chandelier multiple of ATR from highest close
    be_trigger: float | None = 0.15   # after +x gain, stop moves up to entry*(1+be_lock)
    be_lock: float = 0.02
    partial_at: float | None = None   # take partial at +x gain
    partial_frac: float = 0.33
    pyramid_at: float | None = None   # add once when unrealized gain >= x
    pyramid_frac: float = 0.5         # add this fraction of original size
    time_stop: int | None = None      # exit non-winners after N days if gain < time_stop_gain
    time_stop_gain: float = 0.05
    bear_exit_days: int | None = 5    # exit all if SPY<SMA200 N consecutive days (None=off)
    use_regime_gate: bool = True
    lag: int = 0
    slip: float = SLIP
    min_gap_days_reentry: int = 5
    rs_exit: float | None = None      # exit when 126d RS percentile rank falls below x


def run(p: Panel, sig: np.ndarray, score: np.ndarray, cfg: Cfg, start: str, end: str) -> dict:
    dates = p.dates
    i0 = int(dates.searchsorted(pd.Timestamp(start)))
    i1 = int(dates.searchsorted(pd.Timestamp(end), side="right")) - 1
    nT = len(p.tickers)
    F = p.feats
    sma_trail = F[f"sma{cfg.trail_n}"] if cfg.trail == "sma" else None
    atr = F["atr14"]

    cash = cfg.capital
    pos: dict[int, dict] = {}
    orders: list[dict] = []  # {exec_i, kind, j, frac}
    eq_curve = np.full(i1 - i0 + 1, np.nan)
    inv_curve = np.zeros(i1 - i0 + 1)
    cash_curve = np.zeros(i1 - i0 + 1)
    trades: list[dict] = []
    fees = 0.0
    turnover = 0.0
    last_exit_i = {}
    spy_below = 0
    min_cash = cash

    def sell(j, shares, px_raw, i, reason, tr):
        nonlocal cash, fees, turnover
        px = px_raw * (1 - cfg.slip)
        notional = shares * px
        fee = commission(shares, notional) + 0.0000278 * notional
        cash += notional - fee
        fees += fee + shares * px_raw * cfg.slip
        turnover += notional
        tr["proceeds"] += notional - fee
        tr["shares_open"] -= shares
        tr["exit_reason"] = reason
        tr["last_exit_i"] = i

    for i in range(i0, i1 + 1):
        # ---- 1. execute queued orders at open of i
        due = [od for od in orders if od["exec_i"] <= i]
        orders = [od for od in orders if od["exec_i"] > i]
        # exits first (free up cash), then partials, then entries/adds
        for od in sorted(due, key=lambda x: {"exit": 0, "partial": 1, "add": 2, "entry": 3}[x["kind"]]):
            j = od["j"]
            o_px = p.o[i, j]
            if not np.isfinite(o_px):
                if od["kind"] in ("exit", "partial"):
                    orders.append({**od, "exec_i": i + 1})
                continue
            if od["kind"] == "exit" and j in pos:
                tr = pos[j]
                sell(j, tr["shares_open"], o_px, i, od["reason"], tr)
                _close(pos, j, i, p, trades, last_exit_i)
            elif od["kind"] == "partial" and j in pos:
                tr = pos[j]
                sh = tr["shares_open"] * cfg.partial_frac
                sell(j, sh, o_px, i, "partial", tr)
                tr["partial_done"] = True
            elif od["kind"] in ("entry", "add"):
                if od["kind"] == "add" and j not in pos:
                    continue
                if od["kind"] == "entry" and (j in pos or len(pos) >= cfg.max_pos):
                    continue
                buy_px = o_px * (1 + cfg.slip)
                equity = cash + sum(t["shares_open"] * p.o[i, k] for k, t in pos.items() if np.isfinite(p.o[i, k]))
                if od["kind"] == "entry":
                    stop_d = od["stop_d"]
                    notional = min(cfg.risk_per_trade * equity / stop_d, cfg.max_weight * equity)
                else:
                    notional = od["notional"]
                notional = min(notional, cash * 0.995)
                if notional < 25:
                    continue
                shares = notional / buy_px
                fee = commission(shares, notional)
                if notional + fee > cash:
                    shares = (cash - fee) / buy_px
                    notional = shares * buy_px
                    if shares <= 0:
                        continue
                cash -= notional + fee
                fees += fee + shares * o_px * cfg.slip
                turnover += notional
                if od["kind"] == "entry":
                    stop_px = buy_px * (1 - od["stop_d"])
                    pos[j] = dict(j=j, entry_i=i, entry_px=buy_px, shares_open=shares, shares_total=shares,
                                  cost=notional + fee, proceeds=0.0, stop=stop_px, hi=buy_px, below=0,
                                  partial_done=False, pyr_done=False, locked=False, orig_notional=notional,
                                  stop_d=od["stop_d"], exit_reason="", last_exit_i=i)
                else:
                    t = pos[j]
                    t["entry_px"] = (t["entry_px"] * t["shares_open"] + buy_px * shares) / (t["shares_open"] + shares)
                    t["shares_open"] += shares
                    t["shares_total"] += shares
                    t["cost"] += notional + fee
                    t["pyr_done"] = True

        # ---- 2. intraday stops (existing + newly entered)
        for j in list(pos.keys()):
            t = pos[j]
            lo, op = p.l[i, j], p.o[i, j]
            if np.isfinite(lo) and lo <= t["stop"]:
                fill = op if op <= t["stop"] else t["stop"]
                sell(j, t["shares_open"], fill, i, "stop_gap" if op <= t["stop"] else "stop", t)
                _close(pos, j, i, p, trades, last_exit_i)
                orders = [od for od in orders if not (od["j"] == j and od["kind"] in ("exit", "partial", "add"))]

        # ---- 3. close-of-day bookkeeping and decisions
        regime_ok = bool(p.spy_regime_ok[i])
        spy_below = 0 if regime_ok else spy_below + 1
        pend_exit = {od["j"] for od in orders if od["kind"] == "exit"}
        for j, t in pos.items():
            c = p.c[i, j]
            if not np.isfinite(c):
                continue
            t["hi"] = max(t["hi"], c)
            gain = c / t["entry_px"] - 1.0
            if cfg.be_trigger is not None and gain >= cfg.be_trigger:
                t["locked"] = True
                t["stop"] = max(t["stop"], t["entry_px"] * (1 + cfg.be_lock))
            if cfg.trail == "atr" and t["locked"] and np.isfinite(atr[i, j]):
                t["stop"] = max(t["stop"], t["hi"] - cfg.chand_atr * atr[i, j])
            if j in pend_exit:
                continue
            reason = None
            if cfg.trail == "sma" and np.isfinite(sma_trail[i, j]):
                # trail only active once position has proven itself (locked) or after min hold
                if c < sma_trail[i, j]:
                    t["below"] += 1
                else:
                    t["below"] = 0
                if t["below"] >= cfg.trail_confirm and (t["locked"] or not cfg.be_trigger):
                    reason = "trail"
            if reason is None and cfg.rs_exit is not None and np.isfinite(F["rs_rank"][i, j]) \
                    and F["rs_rank"][i, j] < cfg.rs_exit and (i - t["entry_i"]) >= 20:
                reason = "rs"
            if reason is None and cfg.bear_exit_days and spy_below >= cfg.bear_exit_days and not t["locked"]:
                reason = "bear"
            if reason is None and cfg.time_stop and (i - t["entry_i"]) >= cfg.time_stop and not t["locked"] \
                    and gain < cfg.time_stop_gain:
                reason = "time"
            if reason:
                orders.append({"exec_i": i + 1 + cfg.lag, "kind": "exit", "j": j, "reason": reason})
                continue
            if cfg.partial_at is not None and not t["partial_done"] and gain >= cfg.partial_at \
                    and not any(od["j"] == j and od["kind"] == "partial" for od in orders):
                orders.append({"exec_i": i + 1 + cfg.lag, "kind": "partial", "j": j})
            if cfg.pyramid_at is not None and not t["pyr_done"] and gain >= cfg.pyramid_at \
                    and not any(od["j"] == j and od["kind"] == "add" for od in orders) and regime_ok:
                orders.append({"exec_i": i + 1 + cfg.lag, "kind": "add", "j": j,
                               "notional": cfg.pyramid_frac * t["orig_notional"]})

        # new entries
        if (regime_ok or not cfg.use_regime_gate) and i + 1 <= i1:
            n_pending = sum(1 for od in orders if od["kind"] == "entry")
            free = cfg.max_pos - len(pos) + sum(1 for od in orders if od["kind"] == "exit") - n_pending
            if free > 0:
                cand = np.where(sig[i])[0]
                if len(cand):
                    cand = cand[np.argsort(-score[i, cand])]
                    pend_j = {od["j"] for od in orders}
                    for j in cand:
                        if free <= 0:
                            break
                        if j in pos or j in pend_j:
                            continue
                        if i - last_exit_i.get(j, -999) < cfg.min_gap_days_reentry:
                            continue
                        if cfg.stop_atr is not None and np.isfinite(atr[i, j]):
                            sd = float(np.clip(cfg.stop_atr * atr[i, j] / p.c[i, j], 0.05, 0.15))
                        else:
                            sd = cfg.stop_pct
                        orders.append({"exec_i": i + 1 + cfg.lag, "kind": "entry", "j": j, "stop_d": sd})
                        free -= 1

        mv = sum(t["shares_open"] * (p.c[i, j] if np.isfinite(p.c[i, j]) else t["entry_px"]) for j, t in pos.items())
        k = i - i0
        eq_curve[k] = cash + mv
        inv_curve[k] = mv / (cash + mv)
        cash_curve[k] = cash
        min_cash = min(min_cash, cash)

    # liquidate remaining at final close for accounting (marked, not traded)
    for j, t in list(pos.items()):
        c = p.c[i1, j]
        tr = dict(t)
        trades.append(_trade_row(t, p, i1, c * (1 - cfg.slip) * t["shares_open"], open_trade=True))
    eq = pd.Series(eq_curve, index=dates[i0:i1 + 1])
    tdf = pd.DataFrame(trades)
    return dict(equity=eq, invested=pd.Series(inv_curve, index=eq.index), trades=tdf, fees=fees,
                turnover=turnover, min_cash=min_cash, cfg=cfg)


def _trade_row(t, p, i_exit, extra_proceeds=0.0, open_trade=False):
    proceeds = t["proceeds"] + extra_proceeds
    return dict(ticker=p.tickers[t["j"]], entry_date=p.dates[t["entry_i"]], exit_date=p.dates[i_exit],
                hold_days=i_exit - t["entry_i"], cost=t["cost"], proceeds=proceeds,
                ret=proceeds / t["cost"] - 1.0, reason=t["exit_reason"] or ("open" if open_trade else ""),
                open_trade=open_trade)


def _close(pos, j, i, p, trades, last_exit_i):
    t = pos.pop(j)
    trades.append(_trade_row(t, p, i))
    last_exit_i[j] = i


def metrics(res: dict, bench: pd.Series | None = None) -> dict:
    eq = res["equity"].dropna()
    r = eq.pct_change().dropna()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    end, start = eq.iloc[-1], res["cfg"].capital
    cagr = (end / start) ** (1 / yrs) - 1 if end > 0 else -1
    vol = r.std() * np.sqrt(252)
    sharpe = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0
    dn = r[r < 0].std() * np.sqrt(252)
    sortino = r.mean() * 252 / dn if dn and dn > 0 else 0
    mdd = (eq / eq.cummax() - 1).min()
    td = res["trades"]
    td = td[~td.open_trade] if len(td) else td
    if len(td):
        w, ls = td[td.ret > 0], td[td.ret <= 0]
        wr = len(w) / len(td)
        pf = (w.ret.mean() / abs(ls.ret.mean())) if len(ls) and len(w) else np.nan
        streak = mx = 0
        for x in td.sort_values("exit_date").ret:
            streak = streak + 1 if x <= 0 else 0
            mx = max(mx, streak)
    else:
        wr = pf = np.nan
        mx = 0
    return dict(end=end, total=end / start - 1, cagr=cagr, vol=vol, sharpe=sharpe, sortino=sortino, mdd=mdd,
                calmar=cagr / abs(mdd) if mdd < 0 else np.nan, n_trades=len(td), win=wr, payoff=pf, max_loss_streak=mx,
                util=res["invested"].mean(), turnover=res["turnover"] / eq.mean() / yrs, fees=res["fees"],
                min_cash=res["min_cash"])
