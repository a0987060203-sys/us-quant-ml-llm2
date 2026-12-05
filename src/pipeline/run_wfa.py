"""G1: Purged Rolling Walk-Forward Validation (Max 2 Rounds), Ablation, Stress Tests & Case Studies."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DAILY_NEWS_STATS_PATH,
    FEATURE_PANEL_PATH,
    FNSPID_NEWS_PATH,
    OHLCV_PATH,
    OOS_FULL_END,
    OOS_FULL_START,
    OOS_MODERN_END,
    OOS_MODERN_START,
    OOS_YEARS,
    PROCESSED_DIR,
    SEC_PIT_PATH,
    SPY_PATH,
    TRIGGERED_EVENTS_PATH,
    WFA_PURGE_TRADING_DAYS,
)
from src.l1_llm.gemini_batch import load_llm_facts_and_stats
from src.l2_features.build_features import (
    FEATURES_FULL,
    FEATURES_FULL_R2,
    FEATURES_NO_LLM,
    FEATURES_NO_LLM_R2,
    build_feature_panel,
)
from src.l2_meta.models import MetaLabelClassifier
from src.l2_meta.triple_barrier import compute_triple_barrier_labels
from src.l3_backtest.engine import run_backtest, run_spy_buy_and_hold
from src.utils.calendar import TradingCalendar

logger = logging.getLogger(__name__)


def build_and_cache_panel(force: bool = False) -> pd.DataFrame:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if not force and FEATURE_PANEL_PATH.exists():
        panel = pd.read_parquet(FEATURE_PANEL_PATH)
        logger.info("Loaded cached feature panel: %d rows, %d candidates", len(panel), int(panel["is_primary_candidate"].sum()))
        return panel

    ohlcv = pd.read_parquet(OHLCV_PATH)
    spy = pd.read_parquet(SPY_PATH)
    sec_pit = pd.read_parquet(SEC_PIT_PATH)
    daily_news = pd.read_parquet(DAILY_NEWS_STATS_PATH)
    llm_facts, _ = load_llm_facts_and_stats()

    panel = build_feature_panel(
        ohlcv_df=ohlcv,
        spy_df=spy,
        sec_pit_df=sec_pit,
        daily_news_df=daily_news,
        llm_facts_df=llm_facts,
        cutoff_date=None,
    )
    panel.to_parquet(FEATURE_PANEL_PATH, index=False)
    logger.info(
        "Built & cached unified feature panel: %d rows across %d tickers, %d primary candidates",
        len(panel),
        panel["ticker"].nunique(),
        int(panel["is_primary_candidate"].sum()),
    )
    return panel


def generate_purged_wfa_predictions(
    labeled_df: pd.DataFrame,
    cal: TradingCalendar,
    feature_cols: list[str],
    model_type: str,
    rolling_years: int = 6,
    min_train_samples: int = 700,
    use_fold_thresh: bool = False,
) -> dict[str, Any]:
    """Run Purged Rolling Walk-Forward over OOS years 2016..2023."""
    oos_preds: list[pd.DataFrame] = []
    fold_logs: list[dict[str, Any]] = []
    fold_importances: list[pd.Series] = []

    for test_year in OOS_YEARS:
        test_start = pd.Timestamp(f"{test_year}-01-01")
        test_end = pd.Timestamp(f"{test_year}-12-31")
        first_test_td = cal.next_trading_day_on_or_after(test_start)
        assert first_test_td is not None
        purge_td = cal.offset_trading_days(first_test_td, -WFA_PURGE_TRADING_DAYS)
        purge_ts = pd.Timestamp(purge_td) if purge_td is not None else test_start - pd.Timedelta(days=7)

        train_start = pd.Timestamp(f"{test_year - rolling_years}-01-01")
        tr_mask = (
            (labeled_df["date"] >= train_start)
            & (labeled_df["date"] <= purge_ts)
            & (labeled_df["label_end_date"] < test_start)
        )
        window_mode = f"rolling_{rolling_years}y"
        if int(tr_mask.sum()) < min_train_samples:
            tr_mask = (
                (labeled_df["date"] >= pd.Timestamp("2010-01-01"))
                & (labeled_df["date"] <= purge_ts)
                & (labeled_df["label_end_date"] < test_start)
            )
            window_mode = f"expanding_2010_{test_year-1}"

        te_mask = (labeled_df["date"] >= test_start) & (labeled_df["date"] <= test_end)
        tr_df = labeled_df[tr_mask].sort_values(["date", "ticker"]).reset_index(drop=True)
        te_df = labeled_df[te_mask].sort_values(["date", "ticker"]).reset_index(drop=True)

        assert tr_df["label_end_date"].max() < test_start, f"Purge violation in fold {test_year}"
        assert tr_df["date"].max() <= purge_ts

        clf = MetaLabelClassifier(model_type=model_type, feature_names=feature_cols)
        clf.fit(tr_df, tr_df["label"].to_numpy(dtype=int))

        p_oos = clf.predict_proba(te_df)
        p_is_oof_median = float(np.median(clf.predict_proba(tr_df)))
        fold_out = te_df[["ticker", "date", "label", "tb_ret", "news_vol_zscore"]].copy()
        fold_out["prob"] = p_oos
        fold_out["score"] = p_oos
        fold_out["test_year"] = test_year
        if use_fold_thresh:
            fold_out["fold_thresh"] = float(clf.is_oof_q35_)
        oos_preds.append(fold_out)

        if not clf.feature_importances_.empty:
            fold_importances.append(clf.feature_importances_)

        fold_logs.append(
            {
                "test_year": test_year,
                "window_mode": window_mode,
                "n_train": int(len(tr_df)),
                "n_test": int(len(te_df)),
                "train_pos_rate": float(tr_df["label"].mean()),
                "test_pos_rate": float(te_df["label"].mean()) if len(te_df) else 0.0,
                "oos_prob_mean": float(np.mean(p_oos)) if len(p_oos) else 0.0,
                "oos_prob_std": float(np.std(p_oos)) if len(p_oos) else 0.0,
                "is_oof_q35": float(clf.is_oof_q35_),
                "max_train_label_end": str(tr_df["label_end_date"].max().date()),
                **clf.is_cv_metrics,
                "is_prob_median": p_is_oof_median,
            }
        )

    pred_df = pd.concat(oos_preds, ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)
    if fold_importances:
        mean_imp = pd.concat(fold_importances, axis=1).fillna(0.0).mean(axis=1).sort_values(ascending=False)
    else:
        mean_imp = pd.Series(dtype=float)

    return {
        "predictions": pred_df,
        "fold_logs": fold_logs,
        "mean_importances": mean_imp,
    }


def _slice_subperiod_res(
    panel: pd.DataFrame,
    spy: pd.DataFrame,
    signals_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    use_ml_sizing: bool,
    p_thresh: float,
    signal_lag_days: int = 0,
    bear_exit_all: bool = False,
) -> dict[str, Any]:
    return run_backtest(
        panel_df=panel,
        spy_df=spy,
        signals_df=signals_df,
        start_date=start_date,
        end_date=end_date,
        use_ml_sizing=use_ml_sizing,
        p_thresh=p_thresh,
        signal_lag_days=signal_lag_days,
        bear_exit_all=bear_exit_all,
    )


def run_experiment_round(round_num: int = 1) -> dict[str, Any]:
    """Execute Round 1 (Baseline) or Round 2 (Diagnostic Refinement) and save structured results."""
    panel = build_and_cache_panel()
    spy = pd.read_parquet(SPY_PATH)
    spy["date"] = pd.to_datetime(spy["date"]).dt.normalize()
    cal = TradingCalendar(spy["date"])

    events_df = pd.read_parquet(TRIGGERED_EVENTS_PATH)
    llm_facts, llm_stats = load_llm_facts_and_stats()

    if round_num == 2:
        # Round 2 IS-validated broader primary structure (Close > SMA200 + liquidity)
        panel = panel.copy()
        panel["is_primary_candidate"] = (
            panel["is_triggered_event"]
            & (panel["dist_sma200"] > 0.0)
            & (panel["dollar_vol_med20"] >= 5_000_000.0)
            & (panel["close_raw"] >= 5.0)
            & panel["atr14"].notna()
        )
        feat_no_llm = FEATURES_NO_LLM_R2
        feat_full = FEATURES_FULL_R2
        use_fold_thresh = True
        chosen_model = "blend"
        bear_exit_all = False
        p_thresh = 0.50
    else:
        feat_no_llm = FEATURES_NO_LLM
        feat_full = FEATURES_FULL
        use_fold_thresh = False
        chosen_model = "lgbm"
        bear_exit_all = False
        p_thresh = 0.50

    # Label all primary candidates via Triple-Barrier
    tb_df = compute_triple_barrier_labels(panel)
    cand_df = panel[panel["is_primary_candidate"]].merge(
        tb_df, on=["ticker", "date"], how="inner"
    )
    cand_df = cand_df.sort_values(["date", "ticker"]).reset_index(drop=True)
    logger.info(
        "Labeled primary candidates (Round %d): %d total (2010-2015=%d, 2016-2023=%d, pos_rate=%.3f)",
        round_num,
        len(cand_df),
        int((cand_df["date"] <= "2015-12-31").sum()),
        int((cand_df["date"] >= "2016-01-01").sum()),
        float(cand_df["label"].mean()),
    )

    # Arm 2 signals: all OOS primary candidates ranked purely by causal news_vol_zscore
    arm2_signals = cand_df[cand_df["date"] >= OOS_FULL_START][["ticker", "date", "news_vol_zscore"]].copy()
    arm2_signals["score"] = arm2_signals["news_vol_zscore"]
    arm2_signals["prob"] = 0.50

    # Run Purged WFA for LogReg, LGBM, and Blend on both Arm 3 (no LLM) and Arm 4 (with LLM)
    wfa_runs: dict[str, dict[str, Any]] = {}
    for arm_name, feat_cols in [("arm3", feat_no_llm), ("arm4", feat_full)]:
        for m_type in ("logreg", "lgbm", "blend"):
            key = f"{arm_name}_{m_type}"
            logger.info("Running Purged WFA: %s (%d features)...", key, len(feat_cols))
            wfa_runs[key] = generate_purged_wfa_predictions(
                labeled_df=cand_df,
                cal=cal,
                feature_cols=feat_cols,
                model_type=m_type,
                use_fold_thresh=use_fold_thresh,
            )

    if use_fold_thresh:
        p_thresh = round(float(wfa_runs[f"arm4_{chosen_model}"]["predictions"]["fold_thresh"].mean()), 3)

    # Evaluate 4 Arms on BOTH 2016-2023 (Full OOS) and 2019-2023 (Modern Sub-Period)
    periods = {
        "2016_2023": (OOS_FULL_START, OOS_FULL_END),
        "2019_2023": (OOS_MODERN_START, OOS_MODERN_END),
    }

    ablation: dict[str, dict[str, Any]] = {}
    backtest_objects: dict[str, dict[str, Any]] = {}

    for p_label, (p_start, p_end) in periods.items():
        arm1 = run_spy_buy_and_hold(spy, p_start, p_end)
        arm2 = _slice_subperiod_res(panel, spy, arm2_signals, p_start, p_end, use_ml_sizing=False, p_thresh=0.0, bear_exit_all=bear_exit_all)

        arm3_sigs = wfa_runs[f"arm3_{chosen_model}"]["predictions"]
        arm4_sigs = wfa_runs[f"arm4_{chosen_model}"]["predictions"]
        arm3 = _slice_subperiod_res(panel, spy, arm3_sigs, p_start, p_end, use_ml_sizing=True, p_thresh=p_thresh, bear_exit_all=bear_exit_all)
        arm4 = _slice_subperiod_res(panel, spy, arm4_sigs, p_start, p_end, use_ml_sizing=True, p_thresh=p_thresh, bear_exit_all=bear_exit_all)

        # Also log LogReg vs LGBM individual backtests on 2016-2023 for model comparison table
        arm4_lr = _slice_subperiod_res(panel, spy, wfa_runs["arm4_logreg"]["predictions"], p_start, p_end, use_ml_sizing=True, p_thresh=p_thresh, bear_exit_all=bear_exit_all)
        arm4_lg = _slice_subperiod_res(panel, spy, wfa_runs["arm4_lgbm"]["predictions"], p_start, p_end, use_ml_sizing=True, p_thresh=p_thresh, bear_exit_all=bear_exit_all)

        ablation[p_label] = {
            "arm1_spy": arm1["metrics"],
            "arm2_news_rules": arm2["metrics"],
            "arm3_ml_no_llm": arm3["metrics"],
            "arm4_ml_plus_llm": arm4["metrics"],
            "arm4_logreg_only": arm4_lr["metrics"],
            "arm4_lgbm_only": arm4_lg["metrics"],
        }
        backtest_objects[p_label] = {
            "arm1": arm1,
            "arm2": arm2,
            "arm3": arm3,
            "arm4": arm4,
        }

    # Feature Lag Stress Test (+1d, +2d, +3d) on Arm 4 (2016-2023)
    lag_stress: dict[str, Any] = {}
    arm4_sigs_final = wfa_runs[f"arm4_{chosen_model}"]["predictions"]
    for lag in (0, 1, 2, 3):
        lag_res = _slice_subperiod_res(
            panel, spy, arm4_sigs_final, OOS_FULL_START, OOS_FULL_END,
            use_ml_sizing=True, p_thresh=p_thresh, signal_lag_days=lag, bear_exit_all=bear_exit_all,
        )
        lag_stress[f"lag_{lag}d"] = lag_res["metrics"]

    # Top 15 Feature Importances (from Arm 4 LGBM across all 8 OOS folds)
    top15_imp = wfa_runs["arm4_lgbm"]["mean_importances"].head(15)
    top15_list = [{"feature": k, "importance": float(v)} for k, v in top15_imp.items()]

    # Extract 5 Real OOS Case Studies comparing Arm 3 (No LLM) vs Arm 4 (With LLM)
    p3 = wfa_runs[f"arm3_{chosen_model}"]["predictions"].rename(columns={"prob": "prob_arm3", "fold_thresh": "thresh_arm3"}).copy()
    p4 = wfa_runs[f"arm4_{chosen_model}"]["predictions"].rename(columns={"prob": "prob_arm4", "fold_thresh": "thresh_arm4"}).copy()
    p3["date"] = pd.to_datetime(p3["date"]).dt.normalize().astype("datetime64[ns]")
    p4["date"] = pd.to_datetime(p4["date"]).dt.normalize().astype("datetime64[ns]")
    if "thresh_arm3" not in p3.columns:
        p3["thresh_arm3"] = p_thresh
    if "thresh_arm4" not in p4.columns:
        p4["thresh_arm4"] = p_thresh
    ev_sub = events_df[["ticker", "effective_date", "event_id", "digest_raw"]].copy()
    ev_sub["effective_date"] = pd.to_datetime(ev_sub["effective_date"]).dt.normalize().astype("datetime64[ns]")

    comp = p4.merge(p3[["ticker", "date", "prob_arm3", "thresh_arm3"]], on=["ticker", "date"], how="inner")
    comp = comp.merge(
        ev_sub,
        left_on=["ticker", "date"],
        right_on=["ticker", "effective_date"],
        how="left",
    )
    comp = comp.merge(
        llm_facts[
            [
                "event_id",
                "masked_digest",
                "catalyst_type",
                "sentiment_polarity",
                "guidance_direction",
                "red_flag_dilution_or_cut",
                "novelty_score",
            ]
        ],
        on="event_id",
        how="left",
    )
    # Also join actual Arm 3 / Arm 4 realized trades if executed
    arm3_tr = backtest_objects["2016_2023"]["arm3"]["trades"].copy()
    arm4_tr = backtest_objects["2016_2023"]["arm4"]["trades"].copy()
    if not arm3_tr.empty:
        arm3_tr["date"] = pd.to_datetime(arm3_tr["signal_date"]).dt.normalize().astype("datetime64[ns]")
        comp = comp.merge(
            arm3_tr[["ticker", "date", "net_ret", "reason"]].rename(
                columns={"net_ret": "arm3_realized_ret", "reason": "arm3_exit_reason"}
            ),
            on=["ticker", "date"],
            how="left",
        )
    else:
        comp["arm3_realized_ret"] = np.nan
        comp["arm3_exit_reason"] = None
    if not arm4_tr.empty:
        arm4_tr["date"] = pd.to_datetime(arm4_tr["signal_date"]).dt.normalize().astype("datetime64[ns]")
        comp = comp.merge(
            arm4_tr[["ticker", "date", "net_ret", "reason", "winner_lock"]].rename(
                columns={"net_ret": "arm4_realized_ret", "reason": "arm4_exit_reason"}
            ),
            on=["ticker", "date"],
            how="left",
        )
    else:
        comp["arm4_realized_ret"] = np.nan
        comp["arm4_exit_reason"] = None

    # 1) Red-flag interceptions: LLM flagged red_flag or sentiment=-1, Arm 3 passed threshold (and lost), Arm 4 rejected
    intercepts = comp[
        ((comp["red_flag_dilution_or_cut"] == True) | (comp["sentiment_polarity"] == -1))
        & (comp["prob_arm3"] >= comp["thresh_arm3"])
        & (comp["prob_arm4"] < comp["thresh_arm4"])
        & (comp["tb_ret"] < 0)
    ].copy()
    intercepts["prob_drop"] = intercepts["prob_arm3"] - intercepts["prob_arm4"]
    intercepts = intercepts.sort_values(["arm3_realized_ret", "prob_drop"], ascending=[True, False], na_position="last")
    if len(intercepts) < 3:
        intercepts = comp[
            ((comp["red_flag_dilution_or_cut"] == True) | (comp["sentiment_polarity"] == -1))
            & (comp["prob_arm4"] < comp["prob_arm3"])
            & (comp["tb_ret"] < 0)
        ].copy()
        intercepts["prob_drop"] = intercepts["prob_arm3"] - intercepts["prob_arm4"]
        intercepts = intercepts.sort_values("prob_drop", ascending=False)

    # 2) Big winners passed through / upsized by LLM
    winners = comp[
        (comp["sentiment_polarity"] == 1)
        & (comp["prob_arm4"] >= comp["thresh_arm4"])
        & (comp["arm4_realized_ret"].fillna(comp["tb_ret"]) > 0.12)
    ].copy()
    winners["sort_ret"] = winners["arm4_realized_ret"].fillna(winners["tb_ret"])
    winners = winners.sort_values(["sort_ret", "prob_arm4"], ascending=[False, False])

    case_studies: list[dict[str, Any]] = []
    for _, r in intercepts.head(3).iterrows():
        case_studies.append(
            {
                "case_role": "LLM Red-Flag Intercept",
                "ticker": r["ticker"],
                "date": str(pd.Timestamp(r["date"]).date()),
                "masked_digest": str(r.get("masked_digest") or ""),
                "llm_json": {
                    "catalyst_type": str(r.get("catalyst_type")),
                    "sentiment_polarity": int(r["sentiment_polarity"]) if pd.notna(r["sentiment_polarity"]) else 0,
                    "guidance_direction": str(r.get("guidance_direction")),
                    "red_flag_dilution_or_cut": bool(r.get("red_flag_dilution_or_cut")),
                    "novelty_score": int(r["novelty_score"]) if pd.notna(r["novelty_score"]) else 0,
                },
                "prob_arm3": float(r["prob_arm3"]),
                "prob_arm4": float(r["prob_arm4"]),
                "tb_ret": float(r["tb_ret"]),
                "arm3_realized_ret": float(r["arm3_realized_ret"]) if pd.notna(r["arm3_realized_ret"]) else None,
                "arm4_realized_ret": float(r["arm4_realized_ret"]) if pd.notna(r["arm4_realized_ret"]) else None,
            }
        )
    for _, r in winners.head(2).iterrows():
        case_studies.append(
            {
                "case_role": "LLM Positive Catalyst Winner",
                "ticker": r["ticker"],
                "date": str(pd.Timestamp(r["date"]).date()),
                "masked_digest": str(r.get("masked_digest") or ""),
                "llm_json": {
                    "catalyst_type": str(r.get("catalyst_type")),
                    "sentiment_polarity": int(r["sentiment_polarity"]) if pd.notna(r["sentiment_polarity"]) else 0,
                    "guidance_direction": str(r.get("guidance_direction")),
                    "red_flag_dilution_or_cut": bool(r.get("red_flag_dilution_or_cut")),
                    "novelty_score": int(r["novelty_score"]) if pd.notna(r["novelty_score"]) else 0,
                },
                "prob_arm3": float(r["prob_arm3"]),
                "prob_arm4": float(r["prob_arm4"]),
                "tb_ret": float(r["tb_ret"]),
                "arm3_realized_ret": float(r["arm3_realized_ret"]) if pd.notna(r["arm3_realized_ret"]) else None,
                "arm4_realized_ret": float(r["arm4_realized_ret"]) if pd.notna(r["arm4_realized_ret"]) else None,
            }
        )

    summary = {
        "round": round_num,
        "chosen_model": chosen_model,
        "p_thresh": p_thresh,
        "bear_exit_all": bear_exit_all,
        "universe_tickers": int(panel["ticker"].nunique()),
        "total_candidates": int(len(cand_df)),
        "oos_candidates": int((cand_df["date"] >= OOS_FULL_START).sum()),
        "llm_stats": llm_stats,
        "ablation": ablation,
        "lag_stress_2016_2023": lag_stress,
        "top15_importances": top15_list,
        "case_studies": case_studies,
        "models": {
            k: {"fold_logs": v["fold_logs"]}
            for k, v in wfa_runs.items()
        },
    }

    out_path = PROCESSED_DIR / f"wfa_round{round_num}_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("Saved WFA Round %d summary -> %s", round_num, out_path)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=1, choices=[1, 2])
    args = parser.parse_args()
    run_experiment_round(round_num=args.round)
