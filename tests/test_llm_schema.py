"""Tests for L1 Gemini JSON schema validation and causal multi-scale rolling aggregation."""

from __future__ import annotations

import pandas as pd

from src.l1_llm.aggregate_multiscale import aggregate_multiscale_llm_features
from src.l1_llm.gemini_batch import EventFactItem


def test_event_fact_item_pydantic_schema() -> None:
    obj = EventFactItem(
        event_id="AAPL_20200430",
        catalyst_type="earnings_beat_raise",
        sentiment_polarity=1,
        guidance_direction="up",
        red_flag_dilution_or_cut=False,
        novelty_score=5,
    )
    assert obj.sentiment_polarity == 1
    assert obj.novelty_score == 5


def test_multiscale_aggregation_respects_7d_14d_30d_windows() -> None:
    dates = pd.bdate_range("2020-01-02", periods=35)
    panel_idx = pd.DataFrame({"ticker": "TST", "date": dates})
    # Place 1 positive event on day 0, 1 positive event on day 20, 1 red-flag event on day 26
    facts = pd.DataFrame(
        [
            {
                "event_id": f"TST_{dates[0]:%Y%m%d}",
                "ticker": "TST",
                "effective_date": dates[0],
                "catalyst_type": "product_or_contract",
                "sentiment_polarity": 1,
                "guidance_direction": "none",
                "red_flag_dilution_or_cut": False,
                "novelty_score": 4,
            },
            {
                "event_id": f"TST_{dates[20]:%Y%m%d}",
                "ticker": "TST",
                "effective_date": dates[20],
                "catalyst_type": "earnings_beat_raise",
                "sentiment_polarity": 1,
                "guidance_direction": "up",
                "red_flag_dilution_or_cut": False,
                "novelty_score": 5,
            },
            {
                "event_id": f"TST_{dates[26]:%Y%m%d}",
                "ticker": "TST",
                "effective_date": dates[26],
                "catalyst_type": "ma_or_restructuring",
                "sentiment_polarity": -1,
                "guidance_direction": "down",
                "red_flag_dilution_or_cut": True,
                "novelty_score": 5,
            },
        ]
    )

    agg = aggregate_multiscale_llm_features(panel_idx, facts)
    # On day 20: 7d window sees only day 20; 30d window sees day 0 + day 20 (30 calendar days)
    row20 = agg.iloc[20]
    assert row20["llm_material_cnt_7d"] == 1.0
    assert row20["llm_material_cnt_30d"] == 2.0
    assert row20["llm_red_flag_cnt_7d"] == 0.0
    assert row20["llm_is_earnings_beat"] == 1.0

    # On day 26: red flag event on same day, while day 20 is within 7-14 calendar days (dates[26] - dates[20] = 8 cal days!)
    row26 = agg.iloc[26]
    assert row26["llm_curr_red_flag"] == 1.0
    assert row26["llm_red_flag_cnt_7d"] == 1.0
    assert row26["llm_material_cnt_14d"] == 2.0
    assert row26["llm_material_cnt_7d"] == 1.0
