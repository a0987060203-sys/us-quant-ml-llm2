# us-quant-ml-llm2

Standalone US Equity Quantitative Experiment System:
**2010–2023 News-Driven Selection + Free-Tier Cloud Gemini Fact Extraction (7d/14d/30d Multi-Scale) + Unified 5-Dimension ML Meta-Labeling + Asymmetric Rule-Based Exit**.

## Project Structure
- `AGENTS.md`: Full architectural specification & anti-leakage constraints.
- `REPORT.md`: Pure Out-of-Sample (`2016–2023` & `2019–2023`) 4-arm ablation report.
- `src/config.py`: Universe definition (11 GICS sectors) and pipeline parameters.
- `src/utils/calendar.py`: US/Eastern trading calendar & conservative zero-lookahead timestamp alignment.
- `src/l0_data/`:
  - `download_market.py`: Daily split+dividend-adjusted OHLCV downloader (`SPY` + liquid equities).
  - `download_sec_pit.py`: Strictly Point-in-Time SEC EDGAR XBRL fundamentals (anchored on `filed` dates).
  - `download_fnspid.py`: Streaming & byte-indexed FNSPID news extractor (Benzinga + Nasdaq).
  - `news_prefilter.py`: Causal 60d Volume Z-Score & keyword pre-filter funnel (calibrated on 2010–2015 IS volume only).
- `src/l1_llm/`:
  - `masking.py`: `[CORP]` / `[YEAR]` / `[DATE]` anti-memorization masking.
  - `gemini_batch.py`: Official `google-genai` batched extractor (`18` events/call) with SQLite checkpointing.
  - `aggregate_multiscale.py`: Pure `pandas` causal `7d / 14d / 30d` rolling aggregations + acceleration.
- `src/l2_features/`:
  - `build_features.py`: Unified 5-dimension feature matrix with `cutoff_date` truncation support.
- `src/l2_meta/`:
  - `triple_barrier.py`: `T+1 Open` anchored Triple-Barrier labeling with `label_end_date`.
  - `models.py`: Regularized `LogisticRegression` & `LightGBM (max_depth=3)` with chronological `TimeSeriesSplit` calibration.
- `src/l3_backtest/engine.py`: Cash-only Long-Only backtester with gap-down stop, Winner-Lock weekly SMA50 trail, and SPY bear switch.
- `src/pipeline/`:
  - `run_wfa.py`: Purged Rolling Walk-Forward runner, ablation evaluation, lag stress tests, and case-study extraction.
  - `generate_report.py`: Programmatic `REPORT.md` generator.
- `tests/`: Anti-leakage `pytest` verification suite.

## Setup & Execution
```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
export GEMINI_API_KEY="your-api-key"

.venv/bin/python -m src.l0_data.download_market
.venv/bin/python -m src.l0_data.download_sec_pit
.venv/bin/python -m src.l0_data.download_fnspid
.venv/bin/python -m src.l0_data.news_prefilter
.venv/bin/python -m src.l1_llm.gemini_batch
.venv/bin/pytest -v
.venv/bin/python -m src.pipeline.run_wfa --round 1
.venv/bin/python -m src.pipeline.run_wfa --round 2
.venv/bin/python -m src.pipeline.generate_report
```