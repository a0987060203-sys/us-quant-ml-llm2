"""V2 Shared Strategy Definitions, Cross-Sectional Alpha Ranker & Purged WFA Labels."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils.calendar import TradingCalendar

# Curated cross-sectional rank features across all 5 dimensions (No-NLP vs Full Dual-Model)
ML_BASE_FEATURES: list[str] = [
    # Price & Momentum
    "cs_rank_ret_252_skip21",
    "cs_rank_pos_in_52w",
    "cs_rank_dist_52w_high",
    "cs_rank_rs_vs_spy_20d",
    "cs_rank_ret_60d",
    # Volatility Contraction
    "cs_rank_neg_atr_compression",
    "cs_rank_neg_vol_60d",
    "cs_rank_vol_ratio_5d_60d",
    # Flow / Chip Proxy
    "cs_rank_cmf_20d",
    "cs_rank_obv_slope_20d",
    # SEC PIT Fundamentals & PEAD
    "cs_rank_pit_rev_yoy",
    "cs_rank_pit_rev_accel",
    "cs_rank_pit_eps_yoy_std",
    "cs_rank_pit_pead_ret5",
    # Trend / Coverage indicators
    "above_sma200",
    "pit_has_fundamental",
]

ML_LEX_FEATURES: list[str] = [
    "cs_rank_lex_mean_21d",
    "cs_rank_lex_mean_63d",
    "cs_rank_lex_neg_ratio_63d",
    "cs_rank_lex_sent_accel",
]

ML_GEMINI_FEATURES: list[str] = [
    "cs_rank_llm_strength_30d",
    "cs_rank_llm_sent_60d",
]

ML_FINBERT_FEATURES: list[str] = [
    "cs_rank_fb_net_30d",
    "cs_rank_fb_net_60d",
]

ML_STUDENT_FEATURES: list[str] = [
    "cs_rank_dis_sent_21d",
    "cs_rank_dis_sent_63d",
    "cs_rank_dis_neg_ratio_63d",
    "cs_rank_dis_sent_accel",
]

ML_DUAL_FULL_FEATURES: list[str] = (
    ML_BASE_FEATURES + ML_LEX_FEATURES + ML_GEMINI_FEATURES + ML_FINBERT_FEATURES + ML_STUDENT_FEATURES
)


def compute_excess_alpha_labels(
    panel_df: pd.DataFrame,
    spy_df: pd.DataFrame,
    horizon_days: int = 63,
) -> pd.DataFrame:
    """Compute strictly causal-evaluation 63d forward excess return vs SPY (open_{t+1} -> close_{t+h}).

    Also records exact `label_end_date = date_{t+horizon_days}` for strict WFA purge enforcement.
    """
    s = spy_df.copy()
    s["date"] = pd.to_datetime(s["date"]).dt.normalize().astype("datetime64[ns]")
    s = s.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    s["spy_fwd_ret"] = (s["close_adj"].shift(-horizon_days) / s["open_adj"].shift(-1)) - 1.0
    s["label_end_date"] = s["date"].shift(-horizon_days)
    spy_sub = s[["date", "spy_fwd_ret", "label_end_date"]].dropna().copy()

    p = panel_df.copy()
    p["date"] = pd.to_datetime(p["date"]).dt.normalize().astype("datetime64[ns]")
    p = p.sort_values(["ticker", "date"]).reset_index(drop=True)

    frames: list[pd.DataFrame] = []
    for _, g in p.groupby("ticker", sort=False):
        g = g.sort_values("date").copy()
        g["stock_fwd_ret"] = (g["close_adj"].shift(-horizon_days) / g["open_adj"].shift(-1)) - 1.0
        frames.append(g)
    out = pd.concat(frames, ignore_index=True)
    out = out.merge(spy_sub, on="date", how="inner")
    out = out[out["stock_fwd_ret"].notna() & out["spy_fwd_ret"].notna() & out["label_end_date"].notna()].copy()
    out["excess_fwd_ret"] = out["stock_fwd_ret"] - out["spy_fwd_ret"]
    # Bounded cross-sectional rank target in [-0.5, +0.5] per date
    out["target_rank"] = out.groupby("date")["excess_fwd_ret"].rank(pct=True) - 0.5
    out["target_bin"] = (out["target_rank"] > 0.0).astype(int)
    return out


def score_multifactor_v2(
    df: pd.DataFrame,
    nlp_mode: str = "dual_full",
) -> pd.Series:
    """Compute transparent 4-pillar cross-sectional rank score according to ablation mode.

    nlp_mode in {'none', 'lexicon', 'gemini', 'finbert', 'dual_full'}.
    """
    def _rank_col(col: str, invert: bool = False, default: float = 0.5) -> np.ndarray:
        if col not in df.columns:
            return np.full(len(df), default, dtype=float)
        arr = df[col].fillna(default).to_numpy(dtype=float)
        return (1.0 - arr) if invert else arr

    # Pillar 1: SEC PIT Fundamentals & Post-Filing PEAD
    p1 = (
        0.35 * _rank_col("cs_rank_pit_rev_yoy")
        + 0.25 * _rank_col("cs_rank_pit_rev_accel")
        + 0.15 * _rank_col("cs_rank_pit_eps_yoy_std")
        + 0.25 * _rank_col("cs_rank_pit_pead_ret5")
    )
    # Pillar 2: 12-1m Momentum + Volatility Contraction
    p2 = (
        0.40 * _rank_col("cs_rank_ret_252_skip21")
        + 0.35 * _rank_col("cs_rank_neg_atr_compression")
        + 0.25 * _rank_col("cs_rank_pos_in_52w")
    )

    if nlp_mode == "none":
        score = 0.52 * p1 + 0.48 * p2
    elif nlp_mode == "lexicon":
        p3 = (
            0.35 * _rank_col("cs_rank_lex_mean_21d")
            + 0.35 * _rank_col("cs_rank_lex_mean_63d")
            + 0.30 * _rank_col("cs_rank_lex_neg_ratio_63d", invert=True)
        )
        score = 0.38 * p1 + 0.34 * p2 + 0.28 * p3
    elif nlp_mode == "gemini":
        p4 = 0.55 * _rank_col("cs_rank_llm_strength_30d") + 0.45 * _rank_col("cs_rank_llm_sent_60d")
        score = 0.42 * p1 + 0.38 * p2 + 0.20 * p4
    elif nlp_mode == "finbert":
        p4 = 0.45 * _rank_col("cs_rank_fb_net_30d") + 0.55 * _rank_col("cs_rank_fb_net_60d")
        score = 0.42 * p1 + 0.38 * p2 + 0.20 * p4
    elif nlp_mode == "dual_full":
        # Dense Dual-Teacher Student + Lexicon across 779k articles
        p3 = (
            0.35 * _rank_col("cs_rank_dis_sent_21d")
            + 0.25 * _rank_col("cs_rank_dis_sent_63d")
            + 0.20 * _rank_col("cs_rank_lex_mean_63d")
            + 0.20 * _rank_col("cs_rank_lex_neg_ratio_63d", invert=True)
        )
        # Sparse high-conviction Cloud Gemini + Local FinBERT catalyst pillar
        p4 = (
            0.35 * _rank_col("cs_rank_llm_strength_30d")
            + 0.25 * _rank_col("cs_rank_llm_sent_60d")
            + 0.20 * _rank_col("cs_rank_fb_net_30d")
            + 0.20 * _rank_col("cs_rank_fb_net_60d")
        )
        score = 0.34 * p1 + 0.30 * p2 + 0.22 * p3 + 0.14 * p4
    else:
        raise ValueError(f"Unknown nlp_mode: {nlp_mode}")

    return pd.Series(score, index=df.index, dtype=float)


def compute_red_flag_veto_mask(
    df: pd.DataFrame,
    nlp_mode: str = "dual_full",
) -> pd.Series:
    """Identify toxic stocks blocked from entry (or exited) based strictly on NLP/LLM layer."""
    if nlp_mode == "none":
        return pd.Series(False, index=df.index)
    if nlp_mode == "lexicon":
        return (df["lex_neg_ratio_21d"].fillna(0.0) >= 0.65) & (df["news_cnt_21d"].fillna(0.0) >= 3.0)
    if nlp_mode == "gemini":
        return df["llm_red_flag_cnt_30d"].fillna(0.0) > 0
    if nlp_mode == "finbert":
        return df["fb_neg_max_30d"].fillna(0.0) >= 0.78
    if nlp_mode == "dual_full":
        dense_toxic = (df["lex_neg_ratio_21d"].fillna(0.0) >= 0.70) & (df["news_cnt_21d"].fillna(0.0) >= 3.0)
        return (df["dual_red_flag_30d"].fillna(0.0) > 0) | dense_toxic
    raise ValueError(f"Unknown nlp_mode: {nlp_mode}")


def build_monthly_target_weights(
    panel_df: pd.DataFrame,
    spy_df: pd.DataFrame,
    score_col: str,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    nlp_mode: str = "dual_full",
    top_k: int = 12,
    hold_buffer_mult: float = 2.0,
    max_per_sector: int = 3,
    require_above_sma200: bool = True,
    macro_mode: str = "always_on",  # 'always_on', 'soft_bear_50', 'bear_cash_0'
    sizing_mode: str = "equal",  # 'equal', 'inv_vol'
    rebalance_freq: str = "M",  # 'M' (monthly) or '2W' (biweekly)
) -> dict[pd.Timestamp, dict[str, float]]:
    """Convert daily cross-sectional scores into low-turnover target weights with hysteresis & sector caps."""
    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()

    s = spy_df.copy()
    s["date"] = pd.to_datetime(s["date"]).dt.normalize().astype("datetime64[ns]")
    s = s.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    s["spy_sma200"] = s["close_adj"].rolling(200, min_periods=200).mean()
    below = (s["close_adj"] < s["spy_sma200"]).fillna(False).to_numpy()
    consec = np.zeros(len(s), dtype=int)
    c = 0
    for i, b in enumerate(below):
        c = c + 1 if b else 0
        consec[i] = c
    s["spy_consec_below"] = consec
    spy_state = s.set_index("date")[["close_adj", "spy_sma200", "spy_consec_below"]].to_dict(orient="index")

    need_cols = [
        "ticker", "date", "sector", "is_tradable", "above_sma200", "atr_pct", score_col,
        "lex_neg_ratio_21d", "news_cnt_21d", "llm_red_flag_cnt_30d", "fb_neg_max_30d", "dual_red_flag_30d",
    ]
    use_cols = list(dict.fromkeys([c for c in need_cols if c in panel_df.columns]))
    p = panel_df[use_cols].copy()
    p["date"] = pd.to_datetime(p["date"]).dt.normalize().astype("datetime64[ns]")
    # Include the last trading day right before start_ts so initial month-start execution has a signal!
    pre_start = s[s["date"] < start_ts]["date"].max()
    eff_start = pre_start if pd.notna(pre_start) else start_ts
    p = p[(p["date"] >= eff_start) & (p["date"] <= end_ts)].copy()

    if rebalance_freq == "M":
        # Last trading day of each month
        s_win = s[(s["date"] >= eff_start) & (s["date"] <= end_ts)].copy()
        s_win["ym"] = s_win["date"].dt.to_period("M")
        rebal_dates = sorted(s_win.groupby("ym")["date"].max().tolist())
    elif rebalance_freq == "2W":
        all_d = sorted(s[(s["date"] >= eff_start) & (s["date"] <= end_ts)]["date"].tolist())
        rebal_dates = all_d[::10]
    else:
        raise ValueError(f"Unsupported rebalance_freq: {rebalance_freq}")

    p["_veto"] = compute_red_flag_veto_mask(p, nlp_mode=nlp_mode)
    by_date = {dt: grp for dt, grp in p.groupby("date", sort=True)}

    target_weights: dict[pd.Timestamp, dict[str, float]] = {}
    prev_held: set[str] = set()
    hold_rank_cap = int(round(top_k * hold_buffer_mult))

    for dt in rebal_dates:
        dt_ts = pd.Timestamp(dt).normalize()
        sp = spy_state.get(dt_ts)
        exposure = 1.0
        if sp is not None and np.isfinite(sp["spy_sma200"]):
            in_bear = int(sp["spy_consec_below"]) >= 5
            if in_bear and macro_mode == "soft_bear_50":
                exposure = 0.50
            elif in_bear and macro_mode == "bear_cash_0":
                exposure = 0.0

        if exposure <= 0.0:
            target_weights[dt_ts] = {}
            prev_held = set()
            continue

        day_df = by_date.get(dt_ts)
        if day_df is None or day_df.empty:
            continue

        elig = day_df[day_df["is_tradable"] & (~day_df["_veto"]) & day_df[score_col].notna()].copy()
        if require_above_sma200:
            elig = elig[elig["above_sma200"] == 1.0].copy()

        # Fallback if strict SMA200 leaves < top_k // 2 names during sharp rebounds
        if len(elig) < max(4, top_k // 2):
            elig = day_df[day_df["is_tradable"] & (~day_df["_veto"]) & day_df[score_col].notna()].copy()

        elig = elig.sort_values(score_col, ascending=False).reset_index(drop=True)
        if elig.empty:
            target_weights[dt_ts] = {}
            prev_held = set()
            continue

        elig["_rank"] = np.arange(1, len(elig) + 1)
        selected_rows: list[pd.Series] = []
        sector_counts: dict[str, int] = {}
        selected_tickers: set[str] = set()

        # Pass 1: Retain existing holdings still within hold buffer & sector cap
        for _, row in elig.iterrows():
            if len(selected_rows) >= top_k:
                break
            tk = str(row["ticker"])
            sec = str(row["sector"])
            if tk in prev_held and int(row["_rank"]) <= hold_rank_cap:
                if sector_counts.get(sec, 0) < max_per_sector:
                    selected_rows.append(row)
                    selected_tickers.add(tk)
                    sector_counts[sec] = sector_counts.get(sec, 0) + 1

        # Pass 2: Fill remaining slots from top ranked eligible stocks
        for _, row in elig.iterrows():
            if len(selected_rows) >= top_k:
                break
            tk = str(row["ticker"])
            if tk in selected_tickers:
                continue
            sec = str(row["sector"])
            if sector_counts.get(sec, 0) < max_per_sector:
                selected_rows.append(row)
                selected_tickers.add(tk)
                sector_counts[sec] = sector_counts.get(sec, 0) + 1

        if not selected_rows:
            target_weights[dt_ts] = {}
            prev_held = set()
            continue

        sel_df = pd.DataFrame(selected_rows)
        if sizing_mode == "inv_vol":
            inv_v = 1.0 / np.clip(sel_df["atr_pct"].fillna(0.025).to_numpy(dtype=float), 0.01, 0.06)
            raw_w = inv_v / inv_v.sum()
            # Cap single position at 18% of equity
            raw_w = np.clip(raw_w, 0.0, 0.18 / max(exposure, 1e-6))
            raw_w = raw_w / raw_w.sum()
            w_arr = raw_w * exposure
        else:
            w_arr = np.full(len(sel_df), exposure / len(sel_df), dtype=float)

        w_map = {str(tk): float(w) for tk, w in zip(sel_df["ticker"], w_arr)}
        target_weights[dt_ts] = w_map
        prev_held = set(w_map.keys())

    return target_weights


def build_proactive_red_flag_exits(
    panel_df: pd.DataFrame,
    nlp_mode: str = "dual_full",
) -> pd.DataFrame:
    """Return DataFrame of (ticker, date, reason) when fresh Red Flag triggers on day t."""
    if nlp_mode == "none":
        return pd.DataFrame(columns=["ticker", "date", "reason"])
    if nlp_mode == "lexicon":
        mask = (panel_df["lex_neg_ratio_21d"].fillna(0.0) >= 0.78) & (panel_df["news_cnt_21d"].fillna(0.0) >= 4.0)
    elif nlp_mode == "gemini":
        mask = panel_df["llm_curr_red_flag"].fillna(0.0) > 0
    elif nlp_mode == "finbert":
        mask = panel_df["fb_neg_curr"].fillna(0.0) >= 0.80
    elif nlp_mode == "dual_full":
        mask = panel_df["dual_red_flag_curr"].fillna(0.0) > 0
    else:
        return pd.DataFrame(columns=["ticker", "date", "reason"])

    sub = panel_df.loc[mask, ["ticker", "date"]].copy()
    sub["reason"] = "red_flag_exit"
    return sub


def run_purged_wfa_ranker(
    labeled_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    cal: TradingCalendar,
    feature_cols: list[str],
    eval_years: list[int],
    model_type: str = "ridge",
    alpha: float = 300.0,
    logreg_c: float = 0.02,
    train_sample_step: int = 5,
    min_train_rows: int = 1200,
    purge_trading_days: int = 5,
) -> dict[str, Any]:
    """Run strictly purged expanding/rolling WFA predicting 63d forward cross-sectional alpha."""
    all_panel_dates = sorted(pd.to_datetime(panel_df["date"]).dt.normalize().unique())
    pred_frames: list[pd.DataFrame] = []
    fold_logs: list[dict[str, Any]] = []
    coef_list: list[pd.Series] = []

    # Sample training dates evenly every N trading days to limit overlapping-label autocorrelation
    train_dates_allowed = set(all_panel_dates[::train_sample_step])
    tr_base = labeled_df[
        labeled_df["is_tradable"] & labeled_df["date"].isin(train_dates_allowed)
    ].copy()

    for yr in eval_years:
        test_start = pd.Timestamp(f"{yr}-01-01")
        test_end = pd.Timestamp(f"{yr}-12-31")
        first_td = cal.next_trading_day_on_or_after(test_start)
        assert first_td is not None
        pre_td = cal.offset_trading_days(first_td, -1)
        purge_anchor = pd.Timestamp(pre_td).normalize() if pre_td is not None else test_start
        anchor_base = pre_td if pre_td is not None else first_td
        purge_td = cal.offset_trading_days(anchor_base, -purge_trading_days)
        purge_ts = pd.Timestamp(purge_td).normalize() if purge_td is not None else purge_anchor - pd.Timedelta(days=7)

        tr_df = tr_base[
            (tr_base["date"] <= purge_ts) & (tr_base["label_end_date"] < purge_anchor)
        ].sort_values(["date", "ticker"]).reset_index(drop=True)

        assert not tr_df.empty, f"Empty purged training set for fold {yr}"
        assert tr_df["label_end_date"].max() < purge_anchor, f"Purge leak in fold {yr}"
        assert tr_df["date"].max() <= purge_ts, f"Date purge leak in fold {yr}"

        # Restrict to rows where majority of core features are valid (skip early 2009/2010 warmup NaNs)
        valid_feat_cnt = tr_df[feature_cols].notna().sum(axis=1)
        tr_df = tr_df[valid_feat_cnt >= max(4, int(0.45 * len(feature_cols)))].copy()
        if len(tr_df) < min_train_rows:
            # Expand sampling step=2 if needed in earliest fold
            tr_df_alt = labeled_df[
                labeled_df["is_tradable"]
                & labeled_df["date"].isin(set(all_panel_dates[::2]))
                & (labeled_df["date"] <= purge_ts)
                & (labeled_df["label_end_date"] < purge_anchor)
            ].copy()
            valid_alt = tr_df_alt[feature_cols].notna().sum(axis=1)
            tr_df = tr_df_alt[valid_alt >= max(4, int(0.45 * len(feature_cols)))].sort_values(["date", "ticker"]).reset_index(drop=True)

        X_tr = tr_df[feature_cols].to_numpy(dtype=float)
        y_rank = tr_df["target_rank"].to_numpy(dtype=float)
        y_bin = tr_df["target_bin"].to_numpy(dtype=int)

        te_cols = list(dict.fromkeys(["ticker", "date"] + feature_cols))
        te_df = panel_df.loc[
            (panel_df["date"] >= purge_anchor) & (panel_df["date"] <= test_end), te_cols
        ].copy()
        X_te = te_df[feature_cols].to_numpy(dtype=float)

        def _fit_ridge():
            pipe = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="constant", fill_value=0.5, keep_empty_features=True)),
                    ("sc", StandardScaler()),
                    ("reg", Ridge(alpha=alpha, random_state=42)),
                ]
            )
            pipe.fit(X_tr, y_rank)
            return pipe

        def _fit_logreg():
            pipe = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="constant", fill_value=0.5, keep_empty_features=True)),
                    ("sc", StandardScaler()),
                    ("clf", LogisticRegression(C=logreg_c, max_iter=1000, random_state=42)),
                ]
            )
            pipe.fit(X_tr, y_bin)
            return pipe

        def _fit_lgbm():
            pipe = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="constant", fill_value=0.5, keep_empty_features=True)),
                    (
                        "reg",
                        LGBMRegressor(
                            max_depth=2,
                            num_leaves=4,
                            min_child_samples=80,
                            learning_rate=0.03,
                            n_estimators=80,
                            subsample=0.8,
                            subsample_freq=1,
                            colsample_bytree=0.7,
                            reg_alpha=5.0,
                            reg_lambda=25.0,
                            random_state=42,
                            n_jobs=2,
                            verbose=-1,
                        ),
                    ),
                ]
            )
            pipe.fit(X_tr, y_rank)
            return pipe

        if model_type == "ridge":
            m = _fit_ridge()
            raw_pred = m.predict(X_te)
            coef_list.append(pd.Series(m.named_steps["reg"].coef_, index=feature_cols))
        elif model_type == "logreg":
            m = _fit_logreg()
            raw_pred = m.predict_proba(X_te)[:, 1]
            coef_list.append(pd.Series(m.named_steps["clf"].coef_[0], index=feature_cols))
        elif model_type == "lgbm":
            m = _fit_lgbm()
            raw_pred = m.predict(X_te)
            gains = m.named_steps["reg"].booster_.feature_importance(importance_type="gain")
            tot = float(np.sum(gains)) or 1.0
            coef_list.append(pd.Series(gains / tot, index=feature_cols))
        elif model_type == "blend":
            mr = _fit_ridge()
            ml = _fit_lgbm()
            pr = pd.Series(mr.predict(X_te), index=te_df.index).groupby(te_df["date"]).rank(pct=True)
            pl = pd.Series(ml.predict(X_te), index=te_df.index).groupby(te_df["date"]).rank(pct=True)
            raw_pred = (0.55 * pr + 0.45 * pl).to_numpy()
            coef_list.append(pd.Series(mr.named_steps["reg"].coef_, index=feature_cols))
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        te_out = te_df[["ticker", "date"]].copy()
        te_out["ml_raw_score"] = raw_pred
        te_out["ml_rank_score"] = te_out.groupby("date")["ml_raw_score"].rank(pct=True)
        pred_frames.append(te_out)

        fold_logs.append(
            {
                "eval_year": yr,
                "purge_anchor": str(purge_anchor.date()),
                "n_train": int(len(tr_df)),
                "train_start": str(tr_df["date"].min().date()),
                "train_end": str(tr_df["date"].max().date()),
                "max_label_end": str(tr_df["label_end_date"].max().date()),
                "n_eval": int(len(te_df)),
            }
        )

    preds = (
        pd.concat(pred_frames, ignore_index=True)
        .drop_duplicates(subset=["ticker", "date"], keep="last")
        .sort_values(["date", "ticker"])
        .reset_index(drop=True)
    )
    avg_weights = pd.concat(coef_list, axis=1).mean(axis=1).sort_values(ascending=False) if coef_list else pd.Series(dtype=float)
    return {
        "predictions": preds,
        "fold_logs": fold_logs,
        "avg_weights": avg_weights,
    }


def build_h3_bullish_catalyst_signals(
    panel_df: pd.DataFrame,
    nlp_mode: str = "dual_full",
) -> pd.DataFrame:
    """Build causal bullish catalyst + positive PEAD entry signals at close of day t."""
    p = panel_df.copy()
    p["date"] = pd.to_datetime(p["date"]).dt.normalize().astype("datetime64[ns]")
    veto = compute_red_flag_veto_mask(p, nlp_mode=nlp_mode)

    base_ok = (
        p["is_tradable"]
        & (~veto)
        & (p["close_adj"] > p["sma50"])
        & (p["above_sma200"] == 1.0)
        & p["atr14"].notna()
    )

    if nlp_mode == "dual_full":
        news_bull = p["dual_bullish_curr"].fillna(0.0) > 0
        dense_ok = p["dis_sent_21d"].fillna(p["lex_mean_21d"]).fillna(0.0) > -0.05
    elif nlp_mode == "gemini":
        news_bull = (p["llm_curr_sentiment"].fillna(0.0) > 0) & (p["llm_is_noise"].fillna(0.0) == 0)
        dense_ok = True
    elif nlp_mode == "lexicon":
        news_bull = p["lex_mean_21d"].fillna(0.0) >= 0.45
        dense_ok = p["lex_neg_ratio_21d"].fillna(0.0) < 0.20
    else:
        news_bull = pd.Series(False, index=p.index)
        dense_ok = True

    pead_bull = (
        (p["pit_days_since_filing"].fillna(999.0) >= 4)
        & (p["pit_days_since_filing"].fillna(999.0) <= 10)
        & (p["pit_pead_ret5"].fillna(-1.0) >= 0.03)
        & (p["pit_rev_yoy"].fillna(-1.0) >= 0.05)
        & dense_ok
    )

    trig = p[base_ok & (news_bull | pead_bull)].copy()
    if trig.empty:
        return pd.DataFrame(columns=["ticker", "date", "score", "weight_mult"])

    trig["score"] = score_multifactor_v2(trig, nlp_mode=nlp_mode)
    # Modest 1.25x tilt for confirmed dual-model bullish news catalysts
    is_dual = trig["dual_bullish_curr"].fillna(0.0) > 0 if nlp_mode == "dual_full" else False
    trig["weight_mult"] = np.where(is_dual, 1.25, 1.0)
    return trig[["ticker", "date", "score", "weight_mult"]].sort_values(["date", "score"], ascending=[True, False]).reset_index(drop=True)
