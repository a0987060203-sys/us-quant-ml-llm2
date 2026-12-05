"""Build and cache V2 full feature panel strictly using causal feature computation."""

from __future__ import annotations

import logging
import sqlite3
import time

import pandas as pd

from src.config import (
    FEATURE_PANEL_PATH,
    FNSPID_NEWS_PATH,
    OHLCV_PATH,
    PROCESSED_DIR,
    SEC_PIT_PATH,
    SPY_PATH,
    SQLITE_CACHE_PATH,
)
from src.v2_research.features_v2 import build_v2_feature_panel
from src.v2_research.finbert_scorer import FINBERT_CACHE_PATH, build_and_cache_finbert_events

logger = logging.getLogger(__name__)
V2_FEATURE_PANEL_PATH = PROCESSED_DIR / "v2_feature_panel.parquet"


def build_and_cache_v2_panel(force: bool = False) -> pd.DataFrame:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if not force and V2_FEATURE_PANEL_PATH.exists():
        df = pd.read_parquet(V2_FEATURE_PANEL_PATH)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
        logger.info("Loaded cached V2 feature panel: %s", df.shape)
        return df

    t0 = time.time()
    ohlcv = pd.read_parquet(OHLCV_PATH)
    spy = pd.read_parquet(SPY_PATH)
    sec_pit = pd.read_parquet(SEC_PIT_PATH)
    raw_news = pd.read_parquet(FNSPID_NEWS_PATH)

    con = sqlite3.connect(SQLITE_CACHE_PATH)
    llm_facts = pd.read_sql_query("SELECT * FROM llm_facts", con)
    con.close()
    llm_facts["effective_date"] = pd.to_datetime(llm_facts["effective_date"]).dt.normalize()
    llm_facts["red_flag_dilution_or_cut"] = llm_facts["red_flag_dilution_or_cut"].astype(bool)

    finbert_df = pd.read_parquet(FINBERT_CACHE_PATH) if FINBERT_CACHE_PATH.exists() else build_and_cache_finbert_events()
    base_panel = pd.read_parquet(FEATURE_PANEL_PATH) if FEATURE_PANEL_PATH.exists() else None

    v2_panel = build_v2_feature_panel(
        ohlcv_df=ohlcv,
        spy_df=spy,
        sec_pit_df=sec_pit,
        raw_news_df=raw_news,
        llm_facts_df=llm_facts,
        finbert_df=finbert_df,
        cutoff_date=None,
        base_panel_df=base_panel,
    )
    v2_panel.to_parquet(V2_FEATURE_PANEL_PATH, index=False)
    logger.info("Built and cached V2 feature panel %s in %.1fs", v2_panel.shape, time.time() - t0)
    return v2_panel


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_and_cache_v2_panel(force=True)
