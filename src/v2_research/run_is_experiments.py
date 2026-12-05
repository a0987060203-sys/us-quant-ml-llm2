"""Strictly In-Sample (2010-2015) Free Exploration Script for Hypotheses H1-H4.

HARD FIREWALL: Slices all market/news/LLM/FinBERT series <= 2015-12-31 before any experiment.
NEVER reads or evaluates 2016-2023 data.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import PROCESSED_DIR, SPY_PATH
from src.l3_backtest.engine import run_backtest, run_spy_buy_and_hold
from src.utils.calendar import TradingCalendar
from src.v2_research.build_v2_panel_cache import V2_FEATURE_PANEL_PATH
from src.v2_research.portfolio_engine import prepare_backtest_cache, run_event_backtest_v2, run_rebalance_backtest
from src.v2_research.strategies import (
    ML_BASE_FEATURES,
    ML_DUAL_FULL_FEATURES,
    build_h3_bullish_catalyst_signals,
    build_monthly_target_weights,
    build_proactive_red_flag_exits,
    compute_excess_alpha_labels,
    run_purged_wfa_ranker,
    score_multifactor_v2,
)

logger = logging.getLogger(__name__)
IS_HARD_END = pd.Timestamp("2015-12-31")
IS_EXP_JSON_PATH = PROCESSED_DIR / "v2_is_experiments.json"


def _summarize_res(name: str, hypothesis: str, period: str, res: dict[str, Any]) -> dict[str, Any]:
    m = dict(res["metrics"])
    ex = dict(res.get("extra_stats", {}))
    eq = res["equity_curve"]
    eq_tmp = eq.copy()
    eq_tmp["year"] = pd.to_datetime(eq_tmp["date"]).dt.year
    yearly = {}
    prev_val = 10_000.0
    for yr, grp in eq_tmp.groupby("year", sort=True):
        end_v = float(grp["equity"].iloc[-1])
        yearly[int(yr)] = end_v / prev_val - 1.0
        prev_val = end_v

    fallback_util = float((1.0 - eq["cash"] / eq["equity"].replace(0.0, np.nan)).fillna(0.0).mean()) if not eq.empty else 0.0
    fallback_npos = float(eq["n_positions"].mean()) if "n_positions" in eq.columns else 1.0

    return {
        "name": name,
        "hypothesis": hypothesis,
        "period": period,
        **m,
        "avg_utilization": ex.get("avg_utilization", fallback_util),
        "avg_stock_weight": ex.get("avg_stock_weight", fallback_util),
        "avg_spy_weight": ex.get("avg_spy_weight", 0.0),
        "avg_n_positions": ex.get("avg_n_positions", fallback_npos),
        "red_flag_exits": ex.get("red_flag_exits", 0),
        "stop_exits": ex.get("stop_exits", 0),
        "stock_sleeve_pnl": ex.get("stock_sleeve_pnl", m.get("final_equity", 10_000.0) - 10_000.0),
        "spy_sweep_pnl": ex.get("spy_sweep_pnl", 0.0),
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


def run_all_is_experiments() -> dict[str, Any]:
    panel = pd.read_parquet(V2_FEATURE_PANEL_PATH)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize().astype("datetime64[ns]")
    spy = pd.read_parquet(SPY_PATH)
    spy["date"] = pd.to_datetime(spy["date"]).dt.normalize().astype("datetime64[ns]")

    # STRICT FIREWALL: Hard cutoff at 2015-12-31 — ZERO OOS visibility!
    panel = panel[panel["date"] <= IS_HARD_END].sort_values(["ticker", "date"]).reset_index(drop=True)
    spy = spy[spy["date"] <= IS_HARD_END].sort_values("date").reset_index(drop=True)
    assert panel["date"].max() <= IS_HARD_END
    assert spy["date"].max() <= IS_HARD_END

    cal = TradingCalendar(spy["date"])
    env_cache_is = prepare_backtest_cache(panel, spy, "2011-01-03", "2015-12-31")
    logger.info("Built single IS backtest price lookup cache; starting H1-H4 evaluation...")

    proactive_dual = build_proactive_red_flag_exits(panel, nlp_mode="dual_full")
    proactive_gem = build_proactive_red_flag_exits(panel, nlp_mode="gemini")
    proactive_lex = build_proactive_red_flag_exits(panel, nlp_mode="lexicon")
    proactive_fb = build_proactive_red_flag_exits(panel, nlp_mode="finbert")

    results: list[dict[str, Any]] = []

    # --- 0. Benchmarks in IS ---
    v1_sig = panel[panel["is_primary_candidate"]][["ticker", "date", "news_vol_zscore"]].copy()
    v1_sig["score"] = v1_sig["news_vol_zscore"]
    v1_sig["prob"] = 0.50
    for p_label, s_d, e_d in [("2012-2015", "2012-01-03", "2015-12-31"), ("2011-2015", "2011-01-03", "2015-12-31")]:
        spy_res = run_spy_buy_and_hold(spy, s_d, e_d)
        results.append(_summarize_res("SPY Buy & Hold", "Benchmark", p_label, spy_res))
        v1_res = run_backtest(panel, spy, v1_sig, s_d, e_d, use_ml_sizing=False, p_thresh=0.0)
        results.append(_summarize_res("V1_Arm2_NewsRules", "V1_Baseline", p_label, v1_res))

    # Precompute composite scores for each NLP mode
    for mode in ["none", "lexicon", "gemini", "finbert", "dual_full"]:
        panel[f"mf_{mode}"] = score_multifactor_v2(panel, nlp_mode=mode)

    logger.info("Running H1 cross-sectional multi-factor variants...")
    # --- 1. H1 Variants: Multi-Factor Quality-PEAD-Momentum + Dual-Model Dense Sentiment ---
    h1_configs = [
        ("H1_k10_eq_always", 10, 3, "equal", "always_on", "M", True, 3.0),
        ("H1_k12_eq_always", 12, 3, "equal", "always_on", "M", True, 3.0),
        ("H1_k15_eq_always", 15, 4, "equal", "always_on", "M", True, 3.0),
        ("H1_k12_invvol_always", 12, 3, "inv_vol", "always_on", "M", True, 3.0),
        ("H1_k12_eq_softbear50", 12, 3, "equal", "soft_bear_50", "M", True, 3.0),
        ("H1_k12_eq_bearcash0", 12, 3, "equal", "bear_cash_0", "M", True, 3.0),
        ("H1_k12_eq_biweekly", 12, 3, "equal", "always_on", "2W", True, 3.0),
        ("H1_k12_eq_nostop_nopro", 12, 3, "equal", "always_on", "M", False, None),
    ]
    for name, k, sec_cap, sz, mac, freq, use_pro, sl_mult in h1_configs:
        for p_label, s_d, e_d in [("2012-2015", "2012-01-03", "2015-12-31"), ("2011-2015", "2011-01-03", "2015-12-31")]:
            tw = build_monthly_target_weights(
                panel_df=panel,
                spy_df=spy,
                score_col="mf_dual_full",
                start_date=s_d,
                end_date=e_d,
                nlp_mode="dual_full",
                top_k=k,
                hold_buffer_mult=2.0,
                max_per_sector=sec_cap,
                require_above_sma200=True,
                macro_mode=mac,
                sizing_mode=sz,
                rebalance_freq=freq,
            )
            res = run_rebalance_backtest(
                panel_df=panel,
                spy_df=spy,
                target_weights_by_signal_date=tw,
                start_date=s_d,
                end_date=e_d,
                proactive_exit_df=proactive_dual if use_pro else None,
                stop_loss_atr_mult=sl_mult,
                stop_loss_bounds=(0.10, 0.16),
                cached_env=env_cache_is,
            )
            results.append(_summarize_res(name, "H1", p_label, res))

    logger.info("Running H2 Purged IS WFA 63d excess-alpha ML rankers...")
    # --- 2. H2 Variants: Supervised Purged IS WFA 63d Excess-Alpha ML Ranker (2012-2015) ---
    labeled_is = compute_excess_alpha_labels(panel, spy, horizon_days=63)
    eval_yrs_is = [2012, 2013, 2014, 2015]
    ml_diagnostics: dict[str, Any] = {}

    thin_cols = [
        "ticker", "date", "sector", "is_tradable", "above_sma200", "atr_pct",
        "lex_neg_ratio_21d", "news_cnt_21d", "llm_red_flag_cnt_30d", "fb_neg_max_30d", "dual_red_flag_30d",
        "mf_dual_full", "mf_none",
    ]
    panel_thin = panel[thin_cols].copy()

    h2_models = [
        ("H2a_ridge_a300", "ridge", ML_DUAL_FULL_FEATURES, "dual_full", 300.0, "always_on"),
        ("H2a_ridge_a300_soft50", "ridge", ML_DUAL_FULL_FEATURES, "dual_full", 300.0, "soft_bear_50"),
        ("H2b_logreg_c02", "logreg", ML_DUAL_FULL_FEATURES, "dual_full", 300.0, "always_on"),
        ("H2c_lgbm_d2", "lgbm", ML_DUAL_FULL_FEATURES, "dual_full", 300.0, "always_on"),
        ("H2d_blend_ridge_lgbm", "blend", ML_DUAL_FULL_FEATURES, "dual_full", 300.0, "always_on"),
        ("H2_ablation_ridge_no_nlp", "ridge", ML_BASE_FEATURES, "none", 300.0, "always_on"),
        ("H2_ablation_lgbm_no_nlp", "lgbm", ML_BASE_FEATURES, "none", 300.0, "always_on"),
    ]
    ridge_preds_cache: pd.DataFrame | None = None
    ridge_no_nlp_cache: pd.DataFrame | None = None
    lgbm_preds_cache: pd.DataFrame | None = None
    lgbm_no_nlp_cache: pd.DataFrame | None = None
    for name, mtype, fcols, nlp_m, alpha, mac in h2_models:
        logger.info("Fitting IS WFA model: %s", name)
        wfa = run_purged_wfa_ranker(
            labeled_df=labeled_is,
            panel_df=panel,
            cal=cal,
            feature_cols=fcols,
            eval_years=eval_yrs_is,
            model_type=mtype,
            alpha=alpha,
            train_sample_step=5,
            min_train_rows=1000,
        )
        preds = wfa["predictions"].rename(columns={"ml_rank_score": "_ml_score"})
        ic_stat = _eval_rank_ic(preds, labeled_is, score_col="_ml_score")
        ml_diagnostics[name] = {
            **ic_stat,
            "fold_logs": wfa["fold_logs"],
            "top_weights": wfa["avg_weights"].head(15).to_dict(),
        }
        if name == "H2a_ridge_a300":
            ridge_preds_cache = preds[["ticker", "date", "_ml_score"]].rename(columns={"_ml_score": "ridge_rank_score"})
        elif name == "H2_ablation_ridge_no_nlp":
            ridge_no_nlp_cache = preds[["ticker", "date", "_ml_score"]].rename(columns={"_ml_score": "ridge_no_nlp_score"})
        elif name == "H2c_lgbm_d2":
            lgbm_preds_cache = preds[["ticker", "date", "_ml_score"]].rename(columns={"_ml_score": "lgbm_rank_score"})
        elif name == "H2_ablation_lgbm_no_nlp":
            lgbm_no_nlp_cache = preds[["ticker", "date", "_ml_score"]].rename(columns={"_ml_score": "lgbm_no_nlp_score"})

        p_eval = panel_thin.merge(preds[["ticker", "date", "_ml_score"]], on=["ticker", "date"], how="left")
        tw = build_monthly_target_weights(
            panel_df=p_eval,
            spy_df=spy,
            score_col="_ml_score",
            start_date="2012-01-03",
            end_date="2015-12-31",
            nlp_mode=nlp_m,
            top_k=12,
            hold_buffer_mult=2.0,
            max_per_sector=3,
            require_above_sma200=True,
            macro_mode=mac,
            sizing_mode="equal",
        )
        res = run_rebalance_backtest(
            panel_df=panel,
            spy_df=spy,
            target_weights_by_signal_date=tw,
            start_date="2012-01-03",
            end_date="2015-12-31",
            proactive_exit_df=proactive_dual if nlp_m == "dual_full" else None,
            stop_loss_atr_mult=3.0,
            stop_loss_bounds=(0.10, 0.16),
            cached_env=env_cache_is,
        )
        summary = _summarize_res(name, "H2", "2012-2015", res)
        summary.update(ic_stat)
        results.append(summary)

        # Also evaluate pure monthly-veto (no intra-month stop/proactive cash gap) on LGBM models
        if name in ("H2c_lgbm_d2", "H2_ablation_lgbm_no_nlp"):
            res_ns = run_rebalance_backtest(
                panel_df=panel,
                spy_df=spy,
                target_weights_by_signal_date=tw,
                start_date="2012-01-03",
                end_date="2015-12-31",
                proactive_exit_df=None,
                stop_loss_atr_mult=None,
                cached_env=env_cache_is,
            )
            s_ns = _summarize_res(f"{name}_nostop", "H2", "2012-2015", res_ns)
            s_ns.update(ic_stat)
            results.append(s_ns)

    # H2e: Hybrid Ensemble (50% Transparent H1 Multi-Factor + 50% Purged ML Excess-Alpha)
    assert ridge_preds_cache is not None and ridge_no_nlp_cache is not None
    assert lgbm_preds_cache is not None and lgbm_no_nlp_cache is not None
    p_hyb = (
        panel_thin.merge(ridge_preds_cache, on=["ticker", "date"], how="left")
        .merge(ridge_no_nlp_cache, on=["ticker", "date"], how="left")
        .merge(lgbm_preds_cache, on=["ticker", "date"], how="left")
        .merge(lgbm_no_nlp_cache, on=["ticker", "date"], how="left")
    )
    p_hyb["mf_norm"] = p_hyb.groupby("date")["mf_dual_full"].rank(pct=True)
    p_hyb["mf_none_norm"] = p_hyb.groupby("date")["mf_none"].rank(pct=True)
    p_hyb["hybrid_score"] = 0.50 * p_hyb["mf_norm"] + 0.50 * p_hyb["ridge_rank_score"].fillna(p_hyb["mf_norm"])
    p_hyb["hybrid_none_score"] = 0.50 * p_hyb["mf_none_norm"] + 0.50 * p_hyb["ridge_no_nlp_score"].fillna(p_hyb["mf_none_norm"])
    p_hyb["hyb_lgbm_score"] = 0.50 * p_hyb["mf_norm"] + 0.50 * p_hyb["lgbm_rank_score"].fillna(p_hyb["mf_norm"])
    p_hyb["hyb_lgbm_none_score"] = 0.50 * p_hyb["mf_none_norm"] + 0.50 * p_hyb["lgbm_no_nlp_score"].fillna(p_hyb["mf_none_norm"])
    for hname, scol, nlp_m, mac, use_stops in [
        ("H2e_hybrid_always", "hybrid_score", "dual_full", "always_on", True),
        ("H2e_hybrid_soft50", "hybrid_score", "dual_full", "soft_bear_50", True),
        ("H2e_hybrid_no_nlp", "hybrid_none_score", "none", "always_on", True),
        ("H2e_hyb_lgbm_nostop", "hyb_lgbm_score", "dual_full", "always_on", False),
        ("H2e_hyb_lgbm_soft50_ns", "hyb_lgbm_score", "dual_full", "soft_bear_50", False),
        ("H2e_hyb_lgbm_nonlp_ns", "hyb_lgbm_none_score", "none", "always_on", False),
    ]:
        tw = build_monthly_target_weights(
            panel_df=p_hyb,
            spy_df=spy,
            score_col=scol,
            start_date="2012-01-03",
            end_date="2015-12-31",
            nlp_mode=nlp_m,
            top_k=12,
            hold_buffer_mult=2.0,
            max_per_sector=3,
            require_above_sma200=True,
            macro_mode=mac,
            sizing_mode="equal",
        )
        res = run_rebalance_backtest(
            panel_df=panel,
            spy_df=spy,
            target_weights_by_signal_date=tw,
            start_date="2012-01-03",
            end_date="2015-12-31",
            proactive_exit_df=(proactive_dual if (use_stops and nlp_m == "dual_full") else None),
            stop_loss_atr_mult=(3.0 if use_stops else None),
            stop_loss_bounds=(0.10, 0.16),
            cached_env=env_cache_is,
        )
        results.append(_summarize_res(hname, "H2", "2012-2015", res))

    logger.info("Running H3 refactored event-driven catalyst + PEAD variants...")
    # --- 3. H3 Variants: Refactored Bullish Catalyst + PEAD Event Engine ---
    h3_sig = build_h3_bullish_catalyst_signals(panel, nlp_mode="dual_full")
    h3_configs = [
        ("H3a_event_pure_sma100", "sma100", False, 8),
        ("H3a_event_pure_sma50", "sma50", False, 8),
        ("H3b_event_spy_sweep_sma100", "sma100", True, 8),
    ]
    for name, tr_col, use_sweep, max_pos in h3_configs:
        for p_label, s_d, e_d in [("2012-2015", "2012-01-03", "2015-12-31"), ("2011-2015", "2011-01-03", "2015-12-31")]:
            res = run_event_backtest_v2(
                panel_df=panel,
                spy_df=spy,
                signals_df=h3_sig,
                start_date=s_d,
                end_date=e_d,
                proactive_exit_df=proactive_dual,
                max_positions=max_pos,
                trend_exit_col=tr_col,
                use_spy_core_sweep=use_sweep,
                cached_env=env_cache_is,
            )
            results.append(_summarize_res(name, "H3", p_label, res))

    logger.info("Running H4 Dual-Model NLP & LLM ablation ladder...")
    # --- 4. H4 Ablation Ladder on Identical H1_k12_eq_always Engine ---
    h4_modes = [
        ("H4_1_no_nlp", "none", None),
        ("H4_2_lexicon_only", "lexicon", proactive_lex),
        ("H4_3_gemini_only", "gemini", proactive_gem),
        ("H4_4_finbert_only", "finbert", proactive_fb),
        ("H4_5_dual_full", "dual_full", proactive_dual),
    ]
    for name, nlp_m, pro_df in h4_modes:
        for p_label, s_d, e_d in [("2012-2015", "2012-01-03", "2015-12-31"), ("2011-2015", "2011-01-03", "2015-12-31")]:
            tw = build_monthly_target_weights(
                panel_df=panel,
                spy_df=spy,
                score_col=f"mf_{nlp_m}",
                start_date=s_d,
                end_date=e_d,
                nlp_mode=nlp_m,
                top_k=12,
                hold_buffer_mult=2.0,
                max_per_sector=3,
                require_above_sma200=True,
                macro_mode="always_on",
                sizing_mode="equal",
            )
            res = run_rebalance_backtest(
                panel_df=panel,
                spy_df=spy,
                target_weights_by_signal_date=tw,
                start_date=s_d,
                end_date=e_d,
                proactive_exit_df=pro_df,
                stop_loss_atr_mult=3.0,
                stop_loss_bounds=(0.10, 0.16),
                cached_env=env_cache_is,
            )
            results.append(_summarize_res(name, "H4", p_label, res))

            res_ns = run_rebalance_backtest(
                panel_df=panel,
                spy_df=spy,
                target_weights_by_signal_date=tw,
                start_date=s_d,
                end_date=e_d,
                proactive_exit_df=None,
                stop_loss_atr_mult=None,
                cached_env=env_cache_is,
            )
            results.append(_summarize_res(f"{name}_nostop", "H4_NoStop", p_label, res_ns))

    # --- 5. Strictly-IS Dual-Model NLP & Red-Flag Veto Audit ---
    is_veto_mask = (panel["dual_red_flag_30d"] > 0) | (
        (panel["lex_neg_ratio_21d"].fillna(0.0) >= 0.70) & (panel["news_cnt_21d"].fillna(0.0) >= 3.0)
    )
    lab_m = labeled_is[labeled_is["date"] >= "2011-01-01"].copy()
    lab_m["_vetoed"] = (lab_m["dual_red_flag_30d"] > 0) | (
        (lab_m["lex_neg_ratio_21d"].fillna(0.0) >= 0.70) & (lab_m["news_cnt_21d"].fillna(0.0) >= 3.0)
    )
    lab_elig = lab_m[lab_m["is_tradable"] & (lab_m["above_sma200"] == 1.0)]
    ym_last = lab_elig.groupby(lab_elig["date"].dt.to_period("M"))["date"].max().values
    lab_mo = lab_elig[lab_elig["date"].isin(ym_last)]
    is_nlp_diagnostics = {
        "n_tradable_uptrend_month_obs": int(len(lab_mo)),
        "vetoed_obs": int(lab_mo["_vetoed"].sum()),
        "vetoed_mean_excess_63d": float(lab_mo[lab_mo["_vetoed"]]["excess_fwd_ret"].mean()) if lab_mo["_vetoed"].any() else 0.0,
        "clean_mean_excess_63d": float(lab_mo[~lab_mo["_vetoed"]]["excess_fwd_ret"].mean()) if (~lab_mo["_vetoed"]).any() else 0.0,
        "total_panel_veto_flags": int(is_veto_mask.sum()),
    }

    payload = {
        "is_hard_cutoff": str(IS_HARD_END.date()),
        "results": results,
        "ml_diagnostics": ml_diagnostics,
        "is_nlp_diagnostics": is_nlp_diagnostics,
    }
    IS_EXP_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    IS_EXP_JSON_PATH.write_text(json.dumps(payload, indent=2))
    logger.info("Saved IS experiment results to %s (%d runs)", IS_EXP_JSON_PATH, len(results))

    # Print crisp console summary for 2012-2015 and 2011-2015
    df_res = pd.DataFrame(results)
    for per in ["2012-2015", "2011-2015"]:
        print(f"\n=== STRICTLY IS RESULTS ({per}) ===")
        sub = df_res[df_res["period"] == per].sort_values("sharpe", ascending=False)
        for r in sub.itertuples(index=False):
            print(
                f"{r.name:28s} [{r.hypothesis:9s}] | Eq=${r.final_equity:9.2f} | CAGR={r.cagr*100:6.2f}% | "
                f"Sharpe={r.sharpe:5.2f} | MDD={r.mdd*100:6.2f}% | Turn={r.annual_turnover:4.2f}x | "
                f"Util={r.avg_utilization*100:5.1f}% | Trades={r.trade_count:3d} | RF_Ex={r.red_flag_exits:2d}"
            )
    return payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_all_is_experiments()
