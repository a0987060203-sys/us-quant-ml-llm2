"""L1: Pure pandas causal multi-scale aggregation (7d / 14d / 30d + acceleration) of LLM JSON facts."""

from __future__ import annotations

import numpy as np
import pandas as pd

CATALYST_TYPE_WEIGHTS: dict[str, float] = {
    "earnings_beat_raise": 1.50,
    "product_or_contract": 1.25,
    "ma_or_restructuring": 1.10,
    "macro_sector": 0.60,
    "noise": 0.10,
}

GUIDANCE_BONUS: dict[str, float] = {
    "up": 0.60,
    "down": -0.75,
    "neutral": 0.0,
    "none": 0.0,
}

LLM_FEATURE_COLUMNS: list[str] = [
    "llm_strength_7d",
    "llm_strength_14d",
    "llm_strength_30d",
    "llm_pos_density_7d",
    "llm_pos_density_14d",
    "llm_pos_density_30d",
    "llm_red_flag_cnt_7d",
    "llm_red_flag_cnt_14d",
    "llm_red_flag_cnt_30d",
    "llm_guidance_net_7d",
    "llm_guidance_net_14d",
    "llm_guidance_net_30d",
    "llm_material_cnt_7d",
    "llm_material_cnt_14d",
    "llm_material_cnt_30d",
    "llm_novelty_max_7d",
    "llm_strength_accel_7_30",
    "llm_event_accel_7_30",
    "llm_pos_accel_7_30",
    "llm_curr_sentiment",
    "llm_curr_red_flag",
    "llm_curr_novelty",
    "llm_is_earnings_beat",
    "llm_is_product_contract",
    "llm_is_ma_restruct",
    "llm_is_noise",
]


def score_single_event_facts(llm_facts_df: pd.DataFrame) -> pd.DataFrame:
    """Compute scalar numerical event-level features from structured Gemini JSON."""
    if llm_facts_df.empty:
        return pd.DataFrame(
            columns=[
                "ticker", "date", "event_strength", "is_pos", "is_material",
                "is_red_flag", "guidance_score", "novelty_score",
                "sentiment_polarity", "is_earnings_beat", "is_product_contract",
                "is_ma_restruct", "is_noise",
            ]
        )

    df = llm_facts_df.copy()
    df["date"] = pd.to_datetime(df["effective_date"]).dt.normalize()
    df["type_w"] = df["catalyst_type"].map(CATALYST_TYPE_WEIGHTS).fillna(0.2)
    df["guid_b"] = df["guidance_direction"].map(GUIDANCE_BONUS).fillna(0.0)
    df["is_red_flag"] = df["red_flag_dilution_or_cut"].astype(int).astype(float)
    df["novelty_score"] = pd.to_numeric(df["novelty_score"], errors="coerce").fillna(3.0).clip(1.0, 5.0)
    df["sentiment_polarity"] = pd.to_numeric(df["sentiment_polarity"], errors="coerce").fillna(0.0).clip(-1.0, 1.0)

    df["event_strength"] = (
        df["sentiment_polarity"] * df["type_w"]
        + df["guid_b"]
        - 0.90 * df["is_red_flag"]
    ) * (df["novelty_score"] / 5.0)

    df["is_pos"] = (df["sentiment_polarity"] > 0).astype(float)
    df["is_material"] = (df["catalyst_type"] != "noise").astype(float)
    df["guidance_score"] = df["guidance_direction"].map({"up": 1.0, "down": -1.0}).fillna(0.0)
    df["is_earnings_beat"] = (df["catalyst_type"] == "earnings_beat_raise").astype(float)
    df["is_product_contract"] = (df["catalyst_type"] == "product_or_contract").astype(float)
    df["is_ma_restruct"] = (df["catalyst_type"] == "ma_or_restructuring").astype(float)
    df["is_noise"] = (df["catalyst_type"] == "noise").astype(float)

    # Ensure unique (ticker, date) rows
    df = df.sort_values(["ticker", "date"]).drop_duplicates(subset=["ticker", "date"], keep="last")
    return df


def aggregate_multiscale_llm_features(
    panel_index_df: pd.DataFrame,
    llm_facts_df: pd.DataFrame,
    cutoff_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Strictly causal pandas rolling aggregation of LLM facts over 7d, 14d, and 30d calendar windows."""
    base = panel_index_df[["ticker", "date"]].copy()
    base["date"] = pd.to_datetime(base["date"]).dt.normalize().astype("datetime64[ns]")
    if cutoff_date is not None:
        cut = pd.Timestamp(cutoff_date).normalize()
        base = base[base["date"] <= cut].copy()
        facts_in = llm_facts_df.copy()
        facts_in["effective_date"] = pd.to_datetime(facts_in["effective_date"]).dt.normalize().astype("datetime64[ns]")
        facts_in = facts_in[facts_in["effective_date"] <= cut].copy()
    else:
        facts_in = llm_facts_df.copy()

    scored = score_single_event_facts(facts_in)
    if not scored.empty:
        scored["date"] = pd.to_datetime(scored["date"]).dt.normalize().astype("datetime64[ns]")
    merged = base.merge(
        scored[
            [
                "ticker", "date", "event_strength", "is_pos", "is_material",
                "is_red_flag", "guidance_score", "novelty_score",
                "sentiment_polarity", "is_earnings_beat", "is_product_contract",
                "is_ma_restruct", "is_noise",
            ]
        ],
        on=["ticker", "date"],
        how="left",
    )
    merged = merged.sort_values(["ticker", "date"]).reset_index(drop=True)
    merged["has_llm_event"] = merged["event_strength"].notna().astype(float)

    # Same-day event indicators (0 when no triggered event on day t)
    merged["llm_curr_sentiment"] = merged["sentiment_polarity"].fillna(0.0)
    merged["llm_curr_red_flag"] = merged["is_red_flag"].fillna(0.0)
    merged["llm_curr_novelty"] = merged["novelty_score"].fillna(0.0)
    merged["llm_is_earnings_beat"] = merged["is_earnings_beat"].fillna(0.0)
    merged["llm_is_product_contract"] = merged["is_product_contract"].fillna(0.0)
    merged["llm_is_ma_restruct"] = merged["is_ma_restruct"].fillna(0.0)
    merged["llm_is_noise"] = merged["is_noise"].fillna(0.0)

    # Zero-fill additive event metrics for causal calendar rolling sums
    sum_cols = {
        "event_strength": "strength",
        "is_pos": "pos_cnt",
        "has_llm_event": "evt_cnt",
        "is_red_flag": "red_flag_cnt",
        "guidance_score": "guidance_net",
        "is_material": "material_cnt",
    }
    for col in sum_cols:
        merged[col] = merged[col].fillna(0.0)
    merged["_nov_fill"] = merged["novelty_score"].fillna(0.0)

    # Fast exact time-based causal rolling per ticker via DatetimeIndex
    out_frames: list[pd.DataFrame] = []
    for tk, grp in merged.groupby("ticker", sort=False):
        g = grp.set_index("date")
        res = pd.DataFrame(index=g.index)
        res["ticker"] = tk
        res["date"] = g.index

        for days, label in [(7, "7d"), (14, "14d"), (30, "30d")]:
            win = f"{days}D"
            roll = g[list(sum_cols.keys())].rolling(win, closed="right").sum()
            evt_cnt = roll["has_llm_event"].replace(0.0, np.nan)
            res[f"llm_strength_{label}"] = roll["event_strength"].values
            res[f"llm_pos_density_{label}"] = (roll["is_pos"] / evt_cnt).fillna(0.0).values
            res[f"llm_red_flag_cnt_{label}"] = roll["is_red_flag"].values
            res[f"llm_guidance_net_{label}"] = roll["guidance_score"].values
            res[f"llm_material_cnt_{label}"] = roll["is_material"].values

        res["llm_novelty_max_7d"] = g["_nov_fill"].rolling("7D", closed="right").max().fillna(0.0).values

        # News heat / sentiment acceleration: 7d minus scaled 30d baseline
        res["llm_strength_accel_7_30"] = res["llm_strength_7d"] - res["llm_strength_30d"] * (7.0 / 30.0)
        res["llm_event_accel_7_30"] = res["llm_material_cnt_7d"] - res["llm_material_cnt_30d"] * (7.0 / 30.0)
        res["llm_pos_accel_7_30"] = res["llm_pos_density_7d"] - res["llm_pos_density_30d"]

        for col in [
            "llm_curr_sentiment",
            "llm_curr_red_flag",
            "llm_curr_novelty",
            "llm_is_earnings_beat",
            "llm_is_product_contract",
            "llm_is_ma_restruct",
            "llm_is_noise",
        ]:
            res[col] = g[col].values

        out_frames.append(res.reset_index(drop=True))

    out = pd.concat(out_frames, ignore_index=True)
    return out
