"""Single Locked-Vault Pure Out-of-Sample (2016-2023 & 2019-2023) Evaluation Script.

Executes ONCE using exact Champion 1 (V2-C1) and Champion 2 (V2-C2) specifications locked in EXPERIMENTS.md.
Do NOT modify hyperparameters after inspecting OOS outputs.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.config import PROCESSED_DIR, SLIPPAGE_RATE, SPY_PATH, SQLITE_CACHE_PATH
from src.l3_backtest.engine import run_spy_buy_and_hold
from src.utils.calendar import TradingCalendar
from src.v2_research.build_v2_panel_cache import V2_FEATURE_PANEL_PATH
from src.v2_research.finbert_scorer import FINBERT_CACHE_PATH
from src.v2_research.portfolio_engine import prepare_backtest_cache, run_rebalance_backtest
from src.v2_research.strategies import (
    ML_BASE_FEATURES,
    ML_DUAL_FULL_FEATURES,
    build_monthly_target_weights,
    compute_excess_alpha_labels,
    compute_red_flag_veto_mask,
    run_purged_wfa_ranker,
    score_multifactor_v2,
)

logger = logging.getLogger(__name__)
OOS_RESULTS_JSON_PATH = PROCESSED_DIR / "v2_oos_results.json"


def _pack_res(name: str, res: dict[str, Any]) -> dict[str, Any]:
    m = dict(res["metrics"])
    ex = dict(res.get("extra_stats", {}))
    eq = res["equity_curve"]
    eq_tmp = eq.copy()
    eq_tmp["year"] = pd.to_datetime(eq_tmp["date"]).dt.year
    yearly = {}
    prev_val = 10_000.0
    for yr, grp in eq_tmp.groupby("year", sort=True):
        end_v = float(grp["equity"].iloc[-1])
        yearly[str(int(yr))] = end_v / prev_val - 1.0
        prev_val = end_v

    return {
        "name": name,
        **m,
        "avg_utilization": ex.get("avg_utilization", 1.0),
        "avg_n_positions": ex.get("avg_n_positions", 1.0),
        "yearly_returns": yearly,
    }


def _eval_rank_ic(preds_df: pd.DataFrame, labeled_df: pd.DataFrame, score_col: str = "ml_rank_score") -> dict[str, float]:
    m = preds_df.merge(
        labeled_df[["ticker", "date", "excess_fwd_ret", "is_tradable"]],
        on=["ticker", "date"],
        how="inner",
    )
    m = m[m["is_tradable"]].copy()
    m["ym"] = m["date"].dt.to_period("M")
    month_ends = m.groupby("ym")["date"].max().values
    sub = m[m["date"].isin(month_ends)]
    ics = []
    for _, grp in sub.groupby("date"):
        if len(grp) >= 30 and grp[score_col].nunique() > 1:
            ics.append(float(spearmanr(grp[score_col], grp["excess_fwd_ret"]).statistic))
    return {
        "mean_ic_63d": float(np.mean(ics)) if ics else 0.0,
        "icir_63d": float(np.mean(ics) / np.std(ics)) if len(ics) > 2 and np.std(ics) > 1e-9 else 0.0,
    }


def _build_dual8020_score(panel: pd.DataFrame) -> pd.Series:
    p1 = (
        0.35 * panel["cs_rank_pit_rev_yoy"].fillna(0.5)
        + 0.25 * panel["cs_rank_pit_rev_accel"].fillna(0.5)
        + 0.15 * panel["cs_rank_pit_eps_yoy_std"].fillna(0.5)
        + 0.25 * panel["cs_rank_pit_pead_ret5"].fillna(0.5)
    )
    p2 = (
        0.40 * panel["cs_rank_ret_252_skip21"].fillna(0.5)
        + 0.35 * panel["cs_rank_neg_atr_compression"].fillna(0.5)
        + 0.25 * panel["cs_rank_pos_in_52w"].fillna(0.5)
    )
    p_gem_fb = (
        0.35 * panel["cs_rank_llm_strength_30d"].fillna(0.5)
        + 0.25 * panel["cs_rank_llm_sent_60d"].fillna(0.5)
        + 0.20 * panel["cs_rank_fb_net_30d"].fillna(0.5)
        + 0.20 * panel["cs_rank_fb_net_60d"].fillna(0.5)
    )
    p_dense_clean = (
        0.50 * panel["cs_rank_lex_mean_63d"].fillna(0.5)
        + 0.50 * (1.0 - panel["cs_rank_lex_neg_ratio_63d"].fillna(0.5))
    )
    return 0.40 * p1 + 0.36 * p2 + 0.16 * p_gem_fb + 0.08 * p_dense_clean


def run_locked_oos() -> dict[str, Any]:
    logger.info("Loading cached V2 panel & SPY for single locked OOS evaluation...")
    panel = pd.read_parquet(V2_FEATURE_PANEL_PATH)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize().astype("datetime64[ns]")
    spy = pd.read_parquet(SPY_PATH)
    spy["date"] = pd.to_datetime(spy["date"]).dt.normalize().astype("datetime64[ns]")
    cal = TradingCalendar(spy["date"])

    with open(PROCESSED_DIR / "wfa_round2_summary.json", "r", encoding="utf-8") as f:
        v1_r2 = json.load(f)

    # Precompute rule-based scores across full panel (every feature is strictly causal!)
    panel["mf_none"] = score_multifactor_v2(panel, nlp_mode="none")
    panel["mf_finbert"] = score_multifactor_v2(panel, nlp_mode="finbert")
    panel["mf_gemini"] = score_multifactor_v2(panel, nlp_mode="gemini")
    panel["mf_dual8020"] = _build_dual8020_score(panel)

    # Purged Expanding WFA for Champion 2 (V2-C2) & Matched C2_NoNLP over OOS 2016..2023
    labeled_all = compute_excess_alpha_labels(panel, spy, horizon_days=63)
    oos_years = list(range(2016, 2024))

    logger.info("Running Purged Expanding WFA for Champion 2 (V2-C2) & C2_NoNLP (2016..2023)...")
    wfa_c2_dual = run_purged_wfa_ranker(
        labeled_df=labeled_all,
        panel_df=panel,
        cal=cal,
        feature_cols=ML_DUAL_FULL_FEATURES,
        eval_years=oos_years,
        model_type="lgbm",
        train_sample_step=5,
        min_train_rows=1000,
        purge_trading_days=5,
    )
    wfa_c2_nonlp = run_purged_wfa_ranker(
        labeled_df=labeled_all,
        panel_df=panel,
        cal=cal,
        feature_cols=ML_BASE_FEATURES,
        eval_years=oos_years,
        model_type="lgbm",
        train_sample_step=5,
        min_train_rows=1000,
        purge_trading_days=5,
    )

    for log in wfa_c2_dual["fold_logs"]:
        assert pd.Timestamp(log["max_label_end"]) < pd.Timestamp(log["purge_anchor"])

    p_c2_dual = wfa_c2_dual["predictions"].rename(columns={"ml_rank_score": "c2_dual_score"})
    p_c2_nonlp = wfa_c2_nonlp["predictions"].rename(columns={"ml_rank_score": "c2_nonlp_score"})

    oos_lab_sub = labeled_all[labeled_all["date"] >= "2016-01-01"]
    c2_dual_ic = _eval_rank_ic(p_c2_dual, oos_lab_sub, score_col="c2_dual_score")
    c2_nonlp_ic = _eval_rank_ic(p_c2_nonlp, oos_lab_sub, score_col="c2_nonlp_score")
    logger.info("OOS Rank IC63: C2_NoNLP=%.4f vs V2-C2=%.4f", c2_nonlp_ic["mean_ic_63d"], c2_dual_ic["mean_ic_63d"])

    thin_cols = [
        "ticker", "date", "sector", "is_tradable", "above_sma200", "atr_pct",
        "lex_neg_ratio_21d", "news_cnt_21d", "llm_red_flag_cnt_30d", "fb_neg_max_30d", "dual_red_flag_30d",
        "mf_none", "mf_finbert", "mf_gemini", "mf_dual8020",
    ]
    panel_thin = panel.loc[panel["date"] >= "2015-12-01", thin_cols].copy()
    panel_thin = (
        panel_thin.merge(p_c2_dual[["ticker", "date", "c2_dual_score"]], on=["ticker", "date"], how="left")
        .merge(p_c2_nonlp[["ticker", "date", "c2_nonlp_score"]], on=["ticker", "date"], how="left")
    )

    env_oos = prepare_backtest_cache(panel, spy, "2016-01-04", "2023-12-29")

    arms_spec = [
        ("c1_no_nlp", "mf_none", "none", 3.0),
        ("c1_finbert_only", "mf_finbert", "finbert", 3.0),
        ("c1_dual8020", "mf_dual8020", "dual_full", 2.0),
        ("c1_champion_gemini", "mf_gemini", "gemini", 3.0),
        ("c2_no_nlp", "c2_nonlp_score", "none", 2.0),
        ("c2_champion_lgbm_dual", "c2_dual_score", "dual_full", 2.0),
    ]

    periods = {
        "2016_2023": ("2016-01-04", "2023-12-29"),
        "2019_2023": ("2019-01-02", "2023-12-29"),
    }

    ablation: dict[str, dict[str, Any]] = {}
    bt_objects_full: dict[str, dict[str, Any]] = {}
    tw_full: dict[str, dict[pd.Timestamp, dict[str, float]]] = {}

    for p_label, (s_d, e_d) in periods.items():
        spy_res = run_spy_buy_and_hold(spy, s_d, e_d)
        v1_arm4_m = dict(v1_r2["ablation"][p_label]["arm4_ml_plus_llm"])
        v1_arm4_m["name"] = "V1 Arm 4 (Round 2 Blend)"
        v1_arm4_m["avg_utilization"] = None
        v1_arm4_m["avg_n_positions"] = None

        p_dict: dict[str, Any] = {
            "spy_bh": _pack_res("SPY Buy & Hold", spy_res),
            "v1_arm4": v1_arm4_m,
        }

        for key, scol, nlp_m, hbuf in arms_spec:
            tw = build_monthly_target_weights(
                panel_df=panel_thin,
                spy_df=spy,
                score_col=scol,
                start_date=s_d,
                end_date=e_d,
                nlp_mode=nlp_m,
                top_k=12,
                hold_buffer_mult=hbuf,
                max_per_sector=3,
                require_above_sma200=True,
                macro_mode="always_on",
                sizing_mode="equal",
                rebalance_freq="M",
            )
            res = run_rebalance_backtest(
                panel_df=panel,
                spy_df=spy,
                target_weights_by_signal_date=tw,
                start_date=s_d,
                end_date=e_d,
                proactive_exit_df=None,
                stop_loss_atr_mult=None,
                cached_env=env_oos,
            )
            p_dict[key] = _pack_res(key, res)
            if p_label == "2016_2023":
                bt_objects_full[key] = res
                tw_full[key] = tw

        ablation[p_label] = p_dict

    # --- Lag Stress Tests (+0d, +1d, +2d, +3d) & Slippage Stress (20 bps) across 2016-2023 ---
    stress_tests: dict[str, Any] = {}
    for champ_key in ("c1_champion_gemini", "c2_champion_lgbm_dual"):
        c_lag: dict[str, Any] = {}
        for lag in (0, 1, 2, 3):
            res_l = run_rebalance_backtest(
                panel_df=panel,
                spy_df=spy,
                target_weights_by_signal_date=tw_full[champ_key],
                start_date="2016-01-04",
                end_date="2023-12-29",
                proactive_exit_df=None,
                stop_loss_atr_mult=None,
                signal_lag_days=lag,
                cached_env=env_oos,
            )
            c_lag[f"lag_{lag}d"] = _pack_res(f"{champ_key}_lag{lag}", res_l)

        res_20bps = run_rebalance_backtest(
            panel_df=panel,
            spy_df=spy,
            target_weights_by_signal_date=tw_full[champ_key],
            start_date="2016-01-04",
            end_date="2023-12-29",
            proactive_exit_df=None,
            stop_loss_atr_mult=None,
            slippage_rate=0.0020,
            cached_env=env_oos,
        )
        stress_tests[champ_key] = {
            "lag": c_lag,
            "slippage_20bps": _pack_res(f"{champ_key}_20bps", res_20bps),
        }

    # --- OOS Dual-Model Agreement & Red-Flag Veto Audit (2016-2023) ---
    con = sqlite3.connect(SQLITE_CACHE_PATH)
    llm_all = pd.read_sql_query("SELECT * FROM llm_facts", con)
    con.close()
    llm_all["effective_date"] = pd.to_datetime(llm_all["effective_date"]).dt.normalize().astype("datetime64[ns]")
    fb_all = pd.read_parquet(FINBERT_CACHE_PATH)
    fb_all["effective_date"] = pd.to_datetime(fb_all["effective_date"]).dt.normalize().astype("datetime64[ns]")

    oos_evt = llm_all[llm_all["effective_date"] >= "2016-01-01"].merge(
        fb_all[["event_id", "fb_pos", "fb_neg", "fb_net"]], on="event_id", how="inner"
    )
    y_pos = ((oos_evt["sentiment_polarity"] > 0) & (oos_evt["red_flag_dilution_or_cut"] == 0)).astype(int)
    y_neg = ((oos_evt["sentiment_polarity"] < 0) | (oos_evt["red_flag_dilution_or_cut"] == 1)).astype(int)
    oos_auc = {
        "n_events": int(len(oos_evt)),
        "pos_auc": float(roc_auc_score(y_pos, oos_evt["fb_pos"])),
        "neg_redflag_auc": float(roc_auc_score(y_neg, oos_evt["fb_neg"])),
    }

    lab_oos = labeled_all[labeled_all["date"] >= "2016-01-01"].copy()
    ym_oos = lab_oos.groupby(lab_oos["date"].dt.to_period("M"))["date"].max().values
    lab_mo = lab_oos[lab_oos["date"].isin(ym_oos) & lab_oos["is_tradable"] & (lab_oos["above_sma200"] == 1.0)].copy()

    veto_gem = compute_red_flag_veto_mask(lab_mo, "gemini")
    veto_dual = compute_red_flag_veto_mask(lab_mo, "dual_full")
    oos_veto_audit = {
        "n_tradable_uptrend_month_obs": int(len(lab_mo)),
        "gemini_veto_cnt": int(veto_gem.sum()),
        "gemini_veto_mean_ex63": float(lab_mo.loc[veto_gem, "excess_fwd_ret"].mean()) if veto_gem.any() else 0.0,
        "gemini_clean_mean_ex63": float(lab_mo.loc[~veto_gem, "excess_fwd_ret"].mean()),
        "dual_veto_cnt": int(veto_dual.sum()),
        "dual_veto_mean_ex63": float(lab_mo.loc[veto_dual, "excess_fwd_ret"].mean()) if veto_dual.any() else 0.0,
        "dual_clean_mean_ex63": float(lab_mo.loc[~veto_dual, "excess_fwd_ret"].mean()),
    }

    # --- Extract 5 Concrete Real OOS Case Studies (3 Red-Flag Saves + 2 Positive Winners) ---
    llm_sub = llm_all.rename(columns={"effective_date": "llm_date"})[
        ["ticker", "llm_date", "event_id", "masked_digest", "catalyst_type", "sentiment_polarity", "guidance_direction", "red_flag_dilution_or_cut", "novelty_score"]
    ].merge(fb_all[["event_id", "fb_pos", "fb_neg", "fb_net"]], on="event_id", how="left")

    # 1. Red-Flag Vetoes: stocks ranked Top-12 by No-NLP multi-factor on month-end rebalance date, blocked by Gemini/Dual Red-Flag, with steep 63d drop
    lab_mo["mf_none"] = score_multifactor_v2(lab_mo, "none")
    lab_mo["no_nlp_rank"] = lab_mo.groupby("date")["mf_none"].rank(ascending=False)
    rf_cands = lab_mo[
        (lab_mo["no_nlp_rank"] <= 18) & veto_dual & (lab_mo["stock_fwd_ret"] < -0.08)
    ].sort_values(["stock_fwd_ret", "no_nlp_rank"], ascending=[True, True])

    case_studies: list[dict[str, Any]] = []
    used_tickers: set[str] = set()
    for _, row in rf_cands.iterrows():
        if len(case_studies) >= 3:
            break
        tk = str(row["ticker"])
        if tk in used_tickers:
            continue
        dt = pd.Timestamp(row["date"])
        # Find most recent event inside trailing 30d matching this veto
        ev = llm_sub[
            (llm_sub["ticker"] == tk) & (llm_sub["llm_date"] <= dt) & (llm_sub["llm_date"] >= dt - pd.Timedelta(days=30))
        ].sort_values("llm_date", ascending=False)
        if ev.empty:
            continue
        ev0 = ev.iloc[0]
        used_tickers.add(tk)
        case_studies.append(
            {
                "role": "Red-Flag Veto Intercept",
                "ticker": tk,
                "rebal_date": str(dt.date()),
                "event_date": str(pd.Timestamp(ev0["llm_date"]).date()),
                "no_nlp_rank": int(row["no_nlp_rank"]),
                "stock_fwd_63d": float(row["stock_fwd_ret"]),
                "excess_fwd_63d": float(row["excess_fwd_ret"]),
                "masked_digest": str(ev0["masked_digest"]),
                "gemini_json": {
                    "catalyst_type": str(ev0["catalyst_type"]),
                    "sentiment_polarity": int(ev0["sentiment_polarity"]),
                    "guidance_direction": str(ev0["guidance_direction"]),
                    "red_flag_dilution_or_cut": bool(ev0["red_flag_dilution_or_cut"]),
                    "novelty_score": int(ev0["novelty_score"]),
                },
                "finbert": {
                    "fb_pos": float(ev0["fb_pos"]) if pd.notna(ev0["fb_pos"]) else None,
                    "fb_neg": float(ev0["fb_neg"]) if pd.notna(ev0["fb_neg"]) else None,
                    "fb_net": float(ev0["fb_net"]) if pd.notna(ev0["fb_net"]) else None,
                },
            }
        )

    # 2. Big OOS Winners captured by V2-C1 / V2-C2 backed by positive Gemini + FinBERT + SEC PIT
    c1_trades = bt_objects_full["c1_champion_gemini"]["trades"]
    c2_trades = bt_objects_full["c2_champion_lgbm_dual"]["trades"]
    all_win_tr = pd.concat(
        [c1_trades.assign(arm="V2-C1"), c2_trades.assign(arm="V2-C2")], ignore_index=True
    ).sort_values("net_ret", ascending=False)
    for _, tr in all_win_tr.iterrows():
        if len(case_studies) >= 5:
            break
        tk = str(tr["ticker"])
        if tk in used_tickers or pd.isna(tr["signal_date"]):
            continue
        dt = pd.Timestamp(tr["signal_date"])
        ev = llm_sub[
            (llm_sub["ticker"] == tk)
            & (llm_sub["llm_date"] <= dt)
            & (llm_sub["llm_date"] >= dt - pd.Timedelta(days=60))
            & (llm_sub["sentiment_polarity"] > 0)
            & (~llm_sub["red_flag_dilution_or_cut"].astype(bool))
        ].sort_values("llm_date", ascending=False)
        if ev.empty:
            continue
        ev0 = ev.iloc[0]
        p_row = panel[(panel["ticker"] == tk) & (panel["date"] == dt)]
        pit_rev = float(p_row.iloc[0]["pit_rev_yoy"]) if not p_row.empty and pd.notna(p_row.iloc[0]["pit_rev_yoy"]) else None
        used_tickers.add(tk)
        case_studies.append(
            {
                "role": f"Dual-Confirmed Winner ({tr['arm']})",
                "ticker": tk,
                "rebal_date": str(dt.date()),
                "entry_date": str(pd.Timestamp(tr["entry_date"]).date()),
                "exit_date": str(pd.Timestamp(tr["exit_date"]).date()),
                "event_date": str(pd.Timestamp(ev0["llm_date"]).date()),
                "realized_trade_ret": float(tr["net_ret"]),
                "holding_days": int(tr["holding_days"]),
                "pit_rev_yoy": pit_rev,
                "masked_digest": str(ev0["masked_digest"]),
                "gemini_json": {
                    "catalyst_type": str(ev0["catalyst_type"]),
                    "sentiment_polarity": int(ev0["sentiment_polarity"]),
                    "guidance_direction": str(ev0["guidance_direction"]),
                    "red_flag_dilution_or_cut": bool(ev0["red_flag_dilution_or_cut"]),
                    "novelty_score": int(ev0["novelty_score"]),
                },
                "finbert": {
                    "fb_pos": float(ev0["fb_pos"]) if pd.notna(ev0["fb_pos"]) else None,
                    "fb_neg": float(ev0["fb_neg"]) if pd.notna(ev0["fb_neg"]) else None,
                    "fb_net": float(ev0["fb_net"]) if pd.notna(ev0["fb_net"]) else None,
                },
            }
        )

    payload = {
        "ablation": ablation,
        "stress_tests": stress_tests,
        "c2_wfa": {
            "dual_ic": c2_dual_ic,
            "nonlp_ic": c2_nonlp_ic,
            "top15_importances": [{"feature": k, "importance": float(v)} for k, v in wfa_c2_dual["avg_weights"].head(15).items()],
            "fold_logs": wfa_c2_dual["fold_logs"],
        },
        "oos_auc": oos_auc,
        "oos_veto_audit": oos_veto_audit,
        "case_studies": case_studies,
    }
    OOS_RESULTS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OOS_RESULTS_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved locked Pure OOS results -> %s", OOS_RESULTS_JSON_PATH)

    for p_label in ["2016_2023", "2019_2023"]:
        print(f"\n=== PURE OOS RESULTS ({p_label}) ===")
        for key in ["spy_bh", "v1_arm4", "c1_no_nlp", "c1_finbert_only", "c1_dual8020", "c1_champion_gemini", "c2_no_nlp", "c2_champion_lgbm_dual"]:
            m = ablation[p_label][key]
            ut = f"{m['avg_utilization']*100:5.1f}%" if m.get("avg_utilization") is not None else "  N/A "
            print(
                f"{key:24s} | Eq=${m['final_equity']:9.2f} | CAGR={m['cagr']*100:6.2f}% | "
                f"Sh={m['sharpe']:5.2f} | Sort={m['sortino']:5.2f} | MDD={m['mdd']*100:6.2f}% | "
                f"Turn={m['annual_turnover']:4.2f}x | Util={ut} | Trades={m['trade_count']:3d}"
            )
    return payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_locked_oos()
