"""V3 IS-only (2010-2015) exploration. OOS dates are never loaded into any metric (end clamp)."""
from __future__ import annotations
import sys, itertools, time
import pandas as pd
from src.v3_research.features_v3 import load_panel, make_signals
from src.v3_research.engine_v3 import Cfg, run, metrics

IS_START, IS_END = "2010-01-04", "2015-12-31"
H1 = ("2010-01-04", "2012-12-31"); H2 = ("2013-01-02", "2015-12-31")

def fmt(m):
    return (f"end={m['end']:9.0f} cagr={m['cagr']*100:6.1f}% sh={m['sharpe']:5.2f} mdd={m['mdd']*100:6.1f}% "
            f"n={m['n_trades']:4d} win={m['win']*100 if m['win']==m['win'] else 0:4.1f}% pay={m['payoff'] if m['payoff']==m['payoff'] else 0:4.2f} "
            f"streak={m['max_loss_streak']:2d} util={m['util']*100:4.0f}%")

def go(p, sig, score, cfg, rng=(IS_START, IS_END)):
    r = run(p, sig, score, cfg, *rng)
    return metrics(r), r

import numpy as np
UNIV = "all"
def bench(p):
    import pandas as pd
    for nm, rng in [("IS", (IS_START, IS_END)), ("H1", H1), ("H2", H2)]:
        i0 = p.dates.searchsorted(pd.Timestamp(rng[0])); i1 = p.dates.searchsorted(pd.Timestamp(rng[1]), side="right") - 1
        r = pd.DataFrame(p.c[i0:i1 + 1]).pct_change().iloc[1:]
        ew = (1 + r.mean(axis=1)).prod() ** (252 / len(r)) - 1  # daily-rebalanced equal-weight
        spy = (p.spy_c[i1] / p.spy_c[i0]) ** (252 / (i1 - i0)) - 1
        print(f"BENCH {nm}: SPY CAGR {spy*100:.1f}%  EW-pool(daily rebal) CAGR {ew*100:.1f}%  n_tickers={p.c.shape[1]}", flush=True)

def main():
    p = load_panel(universe=UNIV)
    bench(p)
    rows = []
    def rec(tag, cfg, sigkw=None, mode="A"):
        sigkw = sigkw or {}
        sig, sc = make_signals(p, mode, **sigkw)
        m, _ = go(p, sig, sc, cfg)
        m1, _ = go(p, sig, sc, cfg, H1); m2, _ = go(p, sig, sc, cfg, H2)
        print(f"{tag:55s} {fmt(m)} | H1 {m1['cagr']*100:5.1f}% H2 {m2['cagr']*100:5.1f}%", flush=True)
        rows.append(dict(tag=tag, **m, h1=m1['cagr'], h2=m2['cagr']))
    stage = sys.argv[1] if len(sys.argv) > 1 else "1"
    if stage == "1":
        for mode, n in itertools.product(["A", "B", "AB"], [3, 4, 6, 8]):
            rec(f"S1 mode={mode} N={n}", Cfg(max_pos=n), mode=mode)
    if stage == "2":
        for bo, vm, cm, rs, adr in itertools.product([20, 55], [1.0, 1.4], [0.9, 9.0], [0.5, 0.7], [0.02, 0.03]):
            kw = dict(bo_n=bo, vol_min=vm, contr_max=cm, rs_min=rs, adr_min=adr)
            sig, _ = make_signals(p, "A", **kw)
            n_sig = int(sig[p.dates.searchsorted(pd.Timestamp(IS_START)):p.dates.searchsorted(pd.Timestamp(IS_END), side="right")].sum())
            rec(f"S2 A bo={bo} vol={vm} contr={cm} rs={rs} adr={adr} sig={n_sig}", Cfg(max_pos=6, risk_per_trade=0.03), kw, "A")
    if stage == "3":
        grid = {
          "A_loose": ("A", dict(bo_n=20, vol_min=1.2, contr_max=9.0, rs_min=0.7, adr_min=0.025)),
          "A_vcp":   ("A", dict(bo_n=55, vol_min=1.2, contr_max=0.9, rs_min=0.7, adr_min=0.025)),
          "A_fund":  ("A", dict(bo_n=20, vol_min=1.2, contr_max=9.0, rs_min=0.7, adr_min=0.025, require_fund=0.10)),
          "B_ep":    ("B", dict(gap_min=0.07, ep_vol=2.5)),
          "B_ep_earn": ("B", dict(gap_min=0.06, ep_vol=2.0, require_earn_for_ep=True)),
          "AB_fund": ("AB", dict(bo_n=20, vol_min=1.2, contr_max=9.0, rs_min=0.7, adr_min=0.025, require_fund=0.10)),
        }
        for name, (mode, kw) in grid.items():
            for n, rk in itertools.product([3, 5, 8], [0.02, 0.03]):
                rec(f"S3 {name} N={n} risk={rk}", Cfg(max_pos=n, risk_per_trade=rk), kw, mode)
    if stage == "4":  # exit structure on two candidate signal families
        sigs = {"A_loose": ("A", dict(bo_n=20, vol_min=1.2, contr_max=9.0, rs_min=0.7, adr_min=0.025)),
                "B_ep": ("B", dict(gap_min=0.07, ep_vol=2.5))}
        exits = {
          "sma10_be15": dict(trail="sma", trail_n=10), "sma20_be15": dict(trail="sma", trail_n=20),
          "sma50_be15": dict(trail="sma", trail_n=50), "sma20_noBE": dict(trail="sma", trail_n=20, be_trigger=None),
          "sma20_c2": dict(trail="sma", trail_n=20, trail_confirm=2),
          "atr3.5": dict(trail="atr", chand_atr=3.5), "atr5": dict(trail="atr", chand_atr=5.0),
          "stop6": dict(stop_pct=0.06), "stop10": dict(stop_pct=0.10), "stopATR2.5": dict(stop_atr=2.5),
          "partial+30": dict(partial_at=0.30), "partial+20": dict(partial_at=0.20, partial_frac=0.5),
          "pyr+10": dict(pyramid_at=0.10), "pyr+20": dict(pyramid_at=0.20),
          "time40": dict(time_stop=40), "nobear": dict(bear_exit_days=None),
        }
        for sn, (mode, kw) in sigs.items():
            for en, ek in exits.items():
                rec(f"S4 {sn} {en}", Cfg(max_pos=5, risk_per_trade=0.03, **ek), kw, mode)
    if stage == "5":  # final design round: RS-leader family
        sigs = {"L": "L", "LE": "LE", "L+LE": "L+LE"}
        exits = {
          "sma50c2_stop10": dict(trail="sma", trail_n=50, trail_confirm=2, be_trigger=None, stop_pct=0.10),
          "sma50c2_stop6": dict(trail="sma", trail_n=50, trail_confirm=2, be_trigger=None, stop_pct=0.06),
          "sma50_be15_stop8_rs50": dict(trail="sma", trail_n=50, stop_pct=0.08, rs_exit=0.5),
          "sma50_stop6_rs50_t40": dict(trail="sma", trail_n=50, be_trigger=None, confirm=2, stop_pct=0.06, rs_exit=0.5, time_stop=40) if False else dict(trail="sma", trail_n=50, be_trigger=None, trail_confirm=2, stop_pct=0.06, rs_exit=0.5, time_stop=40),
          "sma20c2_stop8_part30": dict(trail="sma", trail_n=20, trail_confirm=2, be_trigger=None, stop_pct=0.08, partial_at=0.30),
          "sma50c2_stop8_pyr15": dict(trail="sma", trail_n=50, trail_confirm=2, be_trigger=None, stop_pct=0.08, pyramid_at=0.15),
        }
        for sn, mode in sigs.items():
            for en, ek in exits.items():
                for n in (5, 8):
                    rec(f"S5 {sn} {en} N={n}", Cfg(max_pos=n, risk_per_trade=0.02, **ek), {}, mode)
    pd.DataFrame(rows).to_csv(f"data/is_v3_stage{stage}.csv", index=False)

if __name__ == "__main__":
    main()
