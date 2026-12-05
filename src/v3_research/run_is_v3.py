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

def main():
    p = load_panel()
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
    pd.DataFrame(rows).to_csv(f"data/is_v3_stage{stage}.csv", index=False)

if __name__ == "__main__":
    main()
