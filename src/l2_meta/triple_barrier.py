"""L2: Triple-Barrier labeling anchored at T+1 Open with exact label_end_date for Purged WFA."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TRIPLE_BARRIER_MAX_HOLD


def compute_triple_barrier_labels(
    panel_df: pd.DataFrame,
    max_hold: int = TRIPLE_BARRIER_MAX_HOLD,
) -> pd.DataFrame:
    """Compute Triple-Barrier labels for primary candidates.

    Anchored at P0 = open_adj[t+1] using ATR14[t] known at close of signal date t.
    Upper barrier: TP = P0 * (1 + clip(3.0 * ATR_t / Close_t, 0.10, 0.15))
    Lower barrier: SL = P0 * (1 - clip(2.0 * ATR_t / Close_t, 0.06, 0.10))
    Conservative tie-break: stop-loss wins if both TP and SL are touched same day;
    gap-down open <= SL immediately resolves as label=0.
    Vertical barrier at t+max_hold: label=1 if Close[t+max_hold] > P0 * 1.005 else 0.
    Returns DataFrame indexed identically to candidate rows with `label`, `label_end_date`,
    `tb_ret`, and `tb_reason`.
    """
    records: list[dict] = []

    for tk, grp in panel_df.groupby("ticker", sort=False):
        g = grp.sort_values("date").reset_index(drop=True)
        cand_idx = np.where(g["is_primary_candidate"].to_numpy())[0]
        if len(cand_idx) == 0:
            continue

        dates = g["date"].to_numpy()
        opens = g["open_adj"].to_numpy(dtype=float)
        highs = g["high_adj"].to_numpy(dtype=float)
        lows = g["low_adj"].to_numpy(dtype=float)
        closes = g["close_adj"].to_numpy(dtype=float)
        atrs = g["atr14"].to_numpy(dtype=float)
        n = len(g)

        for idx in cand_idx:
            entry_idx = idx + 1
            if entry_idx >= n:
                continue
            p0 = opens[entry_idx]
            atr_t = atrs[idx]
            c_t = closes[idx]
            if not (np.isfinite(p0) and p0 > 0 and np.isfinite(atr_t) and c_t > 0):
                continue

            tp_pct = float(np.clip(3.0 * atr_t / c_t, 0.10, 0.15))
            sl_pct = float(np.clip(2.0 * atr_t / c_t, 0.06, 0.10))
            tp_px = p0 * (1.0 + tp_pct)
            sl_px = p0 * (1.0 - sl_pct)

            end_limit = min(n - 1, entry_idx + max_hold - 1)
            label = None
            end_date = dates[end_limit]
            tb_ret = 0.0
            reason = "vertical"

            for j in range(entry_idx, end_limit + 1):
                o_j = opens[j]
                h_j = highs[j]
                l_j = lows[j]
                # On entry day itself, open is p0; gap check applies from day j > entry_idx (or if SL hit intraday)
                if j > entry_idx and o_j <= sl_px:
                    label = 0
                    end_date = dates[j]
                    tb_ret = o_j / p0 - 1.0
                    reason = "sl_gap"
                    break
                if j > entry_idx and o_j >= tp_px:
                    label = 1
                    end_date = dates[j]
                    tb_ret = o_j / p0 - 1.0
                    reason = "tp_gap"
                    break
                if l_j <= sl_px:
                    # Conservative tie-break: SL takes precedence if both touched same day
                    label = 0
                    end_date = dates[j]
                    tb_ret = -sl_pct
                    reason = "sl_intraday"
                    break
                if h_j >= tp_px:
                    label = 1
                    end_date = dates[j]
                    tb_ret = tp_pct
                    reason = "tp_intraday"
                    break

            if label is None:
                c_end = closes[end_limit]
                tb_ret = c_end / p0 - 1.0
                label = 1 if tb_ret > 0.005 else 0
                end_date = dates[end_limit]
                reason = "vertical"

            records.append(
                {
                    "ticker": tk,
                    "date": pd.Timestamp(dates[idx]),
                    "entry_date": pd.Timestamp(dates[entry_idx]),
                    "label": int(label),
                    "label_end_date": pd.Timestamp(end_date),
                    "tb_tp_pct": tp_pct,
                    "tb_sl_pct": sl_pct,
                    "tb_ret": float(tb_ret),
                    "tb_reason": reason,
                }
            )

    if not records:
        return pd.DataFrame(
            columns=[
                "ticker", "date", "entry_date", "label", "label_end_date",
                "tb_tp_pct", "tb_sl_pct", "tb_ret", "tb_reason",
            ]
        )
    out = pd.DataFrame(records)
    for col in ("date", "entry_date", "label_end_date"):
        out[col] = pd.to_datetime(out[col]).astype("datetime64[ns]")
    return out.sort_values(["date", "ticker"]).reset_index(drop=True)
