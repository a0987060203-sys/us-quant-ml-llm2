"""Global configuration, deterministic multi-sector US equity universe, and constants."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"

SQLITE_CACHE_PATH = CACHE_DIR / "llm_facts.sqlite"
OHLCV_PATH = RAW_DIR / "ohlcv.parquet"
SPY_PATH = RAW_DIR / "spy.parquet"
TICKER_META_PATH = RAW_DIR / "ticker_meta.json"
SEC_PIT_PATH = RAW_DIR / "sec_pit_fundamentals.parquet"
FNSPID_NEWS_PATH = RAW_DIR / "fnspid_news.parquet"
TRIGGERED_EVENTS_PATH = PROCESSED_DIR / "triggered_events.parquet"
DAILY_NEWS_STATS_PATH = PROCESSED_DIR / "daily_news_stats.parquet"
FEATURE_PANEL_PATH = PROCESSED_DIR / "feature_panel.parquet"
REPORT_PATH = ROOT_DIR / "REPORT.md"

BENCHMARK_TICKER = "SPY"

# Date bounds
MARKET_START_DATE = "2009-01-01"
MARKET_END_DATE = "2024-04-01"
NEWS_START_DATE = "2009-10-01"
NEWS_END_DATE = "2023-12-31"
EXPERIMENT_START_DATE = "2010-01-04"
EXPERIMENT_END_DATE = "2023-12-29"

# Deterministic ~215-stock multi-sector US equity universe (no cherry-picking winners:
# includes secular decliners & troubled survivors such as INTC, IBM, WBA, T, VZ, F, GM,
# GE, BA, BIIB, GILD, CVS, PFE, SLB, HAL, OXY, PARA, WBD, PYPL, AAL, UAL, DAL, CCL,
# M, KSS, HPQ, WU, XRX, VFC, NWL, WFC, C, USB, KEY, RF, MMM, KHC, DIS, NKE, TGT).
SECTOR_UNIVERSE: dict[str, list[str]] = {
    "Technology": [
        "AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CRM", "ADBE", "CSCO", "ACN", "INTC",
        "IBM", "TXN", "QCOM", "AMD", "AMAT", "LRCX", "KLAC", "MU", "ADI", "INTU",
        "NOW", "SNPS", "CDNS", "HPQ", "HPE", "XRX", "STX", "WDC", "NTAP", "AKAM",
    ],
    "Health Care": [
        "UNH", "JNJ", "LLY", "ABBV", "MRK", "PFE", "TMO", "ABT", "DHR", "AMGN",
        "BMY", "GILD", "BIIB", "CVS", "CI", "ELV", "HUM", "MDT", "SYK", "BSX",
        "ISRG", "VRTX", "REGN", "ZTS", "BDX", "BAX", "WBA", "ALGN", "ILMN", "DXCM",
    ],
    "Financials": [
        "JPM", "BAC", "WFC", "C", "GS", "MS", "BLK", "SCHW", "AXP", "V",
        "MA", "PYPL", "COF", "USB", "PNC", "TFC", "BK", "STT", "KEY", "RF",
        "MET", "PRU", "AFL", "AIG", "TRV", "ALL", "CB", "MMC", "AON", "WU",
    ],
    "Consumer Discretionary": [
        "AMZN", "TSLA", "HD", "LOW", "MCD", "SBUX", "NKE", "TGT", "TJX", "ROST",
        "BKNG", "MAR", "HLT", "CCL", "RCL", "F", "GM", "ORLY", "AZO", "DG",
        "DLTR", "BBY", "M", "KSS", "VFC", "YUM", "CMG", "EBAY", "ETSY", "LEN",
    ],
    "Industrials": [
        "CAT", "DE", "HON", "GE", "BA", "LMT", "RTX", "NOC", "GD", "UNP",
        "CSX", "NSC", "UPS", "FDX", "MMM", "EMR", "ETN", "ITW", "PH", "CMI",
        "PCAR", "AAL", "DAL", "UAL", "LUV", "URI", "WM", "RSG", "CTAS", "FAST",
    ],
    "Communication Services": [
        "GOOGL", "META", "NFLX", "DIS", "CMCSA", "T", "VZ", "TMUS", "CHTR", "EA",
        "TTWO", "OMC", "IPG", "PARA", "WBD", "FOX", "NYT", "MTCH", "LYV",
    ],
    "Consumer Staples": [
        "WMT", "COST", "PG", "KO", "PEP", "PM", "MO", "MDLZ", "CL", "KMB",
        "GIS", "K", "CPB", "CAG", "KHC", "HSY", "SJM", "KR", "SYY", "EL",
        "CLX", "NWL", "TSN", "STZ",
    ],
    "Energy": [
        "XOM", "CVX", "COP", "EOG", "SLB", "HAL", "BKR", "OXY", "MPC", "VLO",
        "PSX", "DVN", "APA", "HES", "KMI", "WMB", "OKE",
    ],
    "Utilities": [
        "NEE", "DUK", "SO", "D", "AEP", "EXC", "SRE", "PCG", "ED", "XEL",
        "PEG", "WEC", "ES", "ETR", "FE", "PPL",
    ],
    "Materials": [
        "LIN", "APD", "SHW", "ECL", "NEM", "FCX", "NUE", "STLD", "DD", "PPG",
        "VMC", "MLM", "ALB", "CF", "MOS", "IP", "PKG",
    ],
    "Real Estate": [
        "AMT", "PLD", "CCI", "EQIX", "PSA", "SPG", "O", "WELL", "DLR", "AVB",
        "EQR", "VTR", "WY", "BXP", "SLG",
    ],
}

UNIVERSE_TICKERS: list[str] = sorted(
    {ticker for tickers in SECTOR_UNIVERSE.values() for ticker in tickers}
)
UNIVERSE_SET: set[str] = set(UNIVERSE_TICKERS)
TICKER_TO_SECTOR: dict[str, str] = {
    ticker: sector
    for sector, tickers in SECTOR_UNIVERSE.items()
    for ticker in tickers
}

# L1 LLM Settings
GEMINI_MODEL_CANDIDATES: list[str] = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.1-flash-lite-preview",
    "gemini-2.5-flash-lite",
]
LLM_BATCH_SIZE = 18  # Strictly within 15-20 events per API call
TARGET_MIN_EVENTS = 3000
TARGET_MAX_EVENTS = 6000

# L2 / L3 Strategy Constants
INITIAL_CAPITAL = 10_000.0
MAX_POSITIONS = 8
BASE_SLOT_WEIGHT = 1.0 / MAX_POSITIONS
MAX_POSITION_WEIGHT = 0.20
ONE_WAY_SLIPPAGE_BPS = 10.0
SLIPPAGE_RATE = ONE_WAY_SLIPPAGE_BPS / 10_000.0
MIN_DOLLAR_VOL_20D = 5_000_000.0
MIN_RAW_PRICE = 5.0
WINNER_LOCK_PCT = 0.15
TIME_STOP_DAYS = 30
TRIPLE_BARRIER_MAX_HOLD = 25
BEAR_SWITCH_CONSECUTIVE_DAYS = 5
WFA_PURGE_TRADING_DAYS = 5

# Backtest Windows
OOS_FULL_START = "2016-01-01"
OOS_FULL_END = "2023-12-31"
OOS_MODERN_START = "2019-01-01"
OOS_MODERN_END = "2023-12-31"
OOS_YEARS = list(range(2016, 2024))
