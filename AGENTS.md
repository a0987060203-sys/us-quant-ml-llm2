# AGENTS.md — US Quant ML + Cloud Gemini LLM News-Driven Experiment Specification

This repository (`us-quant-ml-llm2`) is a completely standalone, from-scratch US equities quantitative experiment system implementing:
**"2010–2023 News-Driven Universe & Event Triggering + Free-Tier Cloud Gemini Fact Extraction (7d/14d/30d Multi-Scale) + Unified 5-Dimension ML Meta-Labeling + Asymmetric Rule-Based Exit"**, producing a Pure Out-of-Sample (Pure OOS) ablation report (`REPORT.md`).

---

## Core Architecture & Engineering Rules

### 1. L0: Fresh Data Ingestion & News-Driven Selection (100% Free Sources)
- **Primary News Event Source**: Stream open-source historical US equity news **FNSPID (2010–2023)** (`Zihan1004/FNSPID` on HuggingFace: `All_external.csv` Benzinga headlines + `nasdaq_exteral_data.csv` Nasdaq articles). If unreachable, fall back to **SEC EDGAR 8-K** filings and document explicitly.
- **Market & PIT Fundamental Data**:
  - Daily OHLCV (`2009-01-01` to `2024-04-01`) via `yfinance` for a deterministic ~215-stock multi-sector high-liquidity US universe + `SPY` benchmark.
  - All OHLC columns uniformly split+dividend adjusted (`factor = Adj Close / Close`) so historical splits never trigger false stop-losses.
  - Strictly Point-in-Time (PIT) quarterly Revenue & EPS from **SEC EDGAR CompanyFacts XBRL API** using `filed` dates (never fiscal `end` dates), taking the earliest filed observation per period to avoid restatement lookahead.
- **News Volume Pre-Filter Funnel**:
  - Remove automated listicle spam headlines.
  - Compute strictly causal trailing 60-trading-day Volume Z-Score (`count` vs `shift(1).rolling(60)`) + balanced material catalyst & red-flag keyword matching.
  - Calibrate thresholds using **ONLY 2010–2015 news volume statistics** (zero return lookahead) to filter out ~95%+ noise and keep **3,000–6,000** anomalous event digests (`~300–420` events/year). T0 stock selection is 100% news-driven.
- **Timestamp Alignment Hard Red-Line**:
  - Convert all timestamps to US/Eastern (`America/New_York`).
  - Pre-close (`< 16:00:00 ET`) on a trading day -> same trading day.
  - After-hours (`>= 16:00:00 ET`), weekends, or holidays -> next trading day (`> calendar_date`).
  - **Conservative Date-Only Policy**: Records with `00:00:00 UTC` (date-only / unverified intraday time) are treated conservatively as after-hours and shifted to the next trading day strictly after that calendar date to guarantee zero lookahead bias.
  - SEC EDGAR filings: shifted conservatively to the next trading day strictly after `filed` date.

### 2. L1: `$0` Free-Tier Cloud Gemini Batch Parsing + Pandas Multi-Scale Aggregation
- **SDK & Model**: Official `google-genai` SDK reading `GEMINI_API_KEY` from environment / `.env`. Auto-select available Free-Tier Lite model (`gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-3.1-flash-lite-preview`, or `gemini-2.5-flash-lite`).
- **Quota-Saving Free-Tier Mechanics**:
  - **Batch Packing**: Pack **15–20 event digests per API call** (target: 18) returning a JSON array keyed by `event_id` (~200–350 API calls total for 3,000–6,000 events). Never 1 call per article.
  - **SQLite Checkpointing & Retry**: Commit every batch immediately to `data/cache/llm_facts.sqlite`. Exponential backoff on HTTP `429`/`503` and full resume support.
- **Anti-Memorization Masking**:
  - Mask company names and ticker symbols -> `[CORP]`, 4-digit years (`1990–2029`) & `FYxx` -> `[YEAR]`, explicit dates -> `[DATE]` before sending to Gemini.
  - Strictly forbid return prediction or buy/sell opinions. Enforce objective fact JSON:
    - `catalyst_type`: `"earnings_beat_raise" | "product_or_contract" | "ma_or_restructuring" | "macro_sector" | "noise"`
    - `sentiment_polarity`: `-1 | 0 | 1`
    - `guidance_direction`: `"up" | "down" | "neutral" | "none"`
    - `red_flag_dilution_or_cut`: `bool`
    - `novelty_score`: `1..5`
- **Pandas Zero-Cost Multi-Scale Aggregation**:
  - Strictly causal rolling windows (`effective_date <= t`) over **1 Month (30d)**, **2 Weeks (14d)**, and **1 Week (7d)** computing catalyst strength, positive density, red-flag counts, guidance net score, material event counts, plus **news acceleration (7d minus 30d scaled mean)**.

### 3. L2: Unified 5-Dimension Features + Meta-Labeling Win-Rate Filter
- **Single Unified Matrix** (all 5 dimensions fed into one model):
  1. Price (trend distance to SMA20/50/200, SMA50 slope, 52w position, 20d breakout, gap, close-in-range, multi-horizon returns, RS vs SPY).
  2. Volume / Volatility (20d volume ratio, 5d/60d volume ratio, ATR%, ATR compression ratio, Bollinger width).
  3. Flow / Chip Proxy (20d OBV slope, 20d CMF, accumulation/distribution day ratios).
  4. Fundamental (SEC PIT YoY revenue growth, revenue acceleration, EPS YoY standardized change, days since filing, causal 5-day PEAD).
  5. News / Sentiment + Regime (SPY > SMA200 regime, SPY 20d return/vol, L0 causal news intensity, L1 7d/14d/30d LLM JSON aggregates & acceleration).
- **Two-Stage Meta-Labeling**:
  - Primary candidates: triggered news event on `t` + basic trend/liquidity filter (`close > sma50`, `vol_ratio_20d >= 1.0`, `dollar_vol_med20 >= $5M`, `close_raw >= $5`).
  - Triple-Barrier labeling anchored at `open_{t+1}`: TP `+10%..+15%` (`3*ATR`), SL `-6%..-10%` (`2*ATR`), max hold `25` trading days (conservative intraday SL tie-break; record exact `label_end_date`).
  - Shallow strongly regularized classifiers (`LogisticRegression` and `LightGBM` with `max_depth <= 3`) calibrated via chronological `TimeSeriesSplit` inside each training fold to predict calibrated win probability `p` and scale position weights.

### 4. L3: Asymmetric Rule-Based Exit & Realistic Friction
- **Cash-Only Long-Only Portfolio**: `$10,000` initial capital, fractional shares supported, `MAX_POSITIONS = 8`, max single weight `20%`, next-day open execution (`T+1 Open`).
- **Friction**: `10 bps` one-way slippage on every buy/sell + IBKR-like commission (`min(1% notional, max($1.00, $0.005/sh))`) + SEC sell fee.
- **Asymmetric Exits**:
  - Initial Hard Stop (`2*ATR`, `6%–10%`): gap-through opens fill at `open_{d}` (never stop price); intraday touches fill at `stop_price`.
  - **Winner-Lock**: unrealized close return `>= +15%` locks a breakeven+2% floor, disables 30d time-stop, and trails via **weekly-close `< SMA50`** confirmation (executed at next trading day's open).
  - Non-winner time stop: `30` trading days.
  - SPY Bear-Market Master Switch: block new entries when `SPY < SMA200`; exit non-locked open positions if `SPY < SMA200` for 5 consecutive days.

### 5. G1: Anti-Overfitting Validation & Delivery Discipline
- **Purged Rolling Walk-Forward**: initial IS `2010–2015` -> `2016`, rolling 6-year IS window advancing annually through `2023`, enforcing `label_end_date < test_year_start` and a 5-trading-day purge buffer. Report both **`2016–2023` Pure OOS** and **`2019–2023` Modern Sub-Period**.
- **Anti-Leakage `pytest` Suite**: masking/timestamps/purge verification, 5-date random truncation numerical equality (`atol=1e-10`), synthetic gap-down stop & Winner-Lock tests, and `+1d/+2d/+3d` lag stress tests.
- **Strict Trial Budget**: maximum **2 WFA rounds** (Round 1 Baseline -> Round 2 Diagnostic Refinement).
- **Git Hygiene**: `.env`, `data/`, `*.parquet`, `*.csv`, `*.sqlite`, `.venv/` are strictly excluded by `.gitignore` and must never be committed.
