"""V3 universe expansion: S&P 400 (all) + seeded random 100 of S&P 600 (current constituents, Wikipedia).
Survivor-biased by construction (current members with >=1000 trading days in 2010-2023); disclosed in report."""
from __future__ import annotations
import json, logging, random
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from src.config import RAW_DIR, UNIVERSE_TICKERS, MARKET_START_DATE, MARKET_END_DATE
from src.l0_data import download_market as dm, download_sec_pit as ds

EXT_OHLCV = RAW_DIR / "ohlcv_ext.parquet"
EXT_SEC = RAW_DIR / "sec_pit_ext.parquet"
EXT_META = RAW_DIR / "ticker_meta_ext.json"

def ext_tickers():
    d = json.load(open(RAW_DIR / "sp_midsmall.json"))
    rnd = random.Random(42)
    small = sorted(set(d["600"]))
    pick = rnd.sample(small, 100)
    t = sorted(set(d["400"]) | set(pick))
    return [x for x in t if x not in set(UNIVERSE_TICKERS) and x != "SPY"]

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    tks = ext_tickers(); print(len(tks), "ext candidates")
    p1, p2 = dm._to_unix(MARKET_START_DATE), dm._to_unix(MARKET_END_DATE)
    frames = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(dm._download_single_chart, t, p1, p2): t for t in tks}
        for k, f in enumerate(as_completed(futs)):
            df = f.result()
            if df is not None and len(df[(df.date >= "2010-01-01") & (df.date <= "2023-12-31")]) >= 1000:
                frames.append(df)
            if k % 100 == 0: print("mkt", k, len(frames), flush=True)
    ohlcv = pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"])
    ohlcv.to_parquet(EXT_OHLCV, index=False)
    kept = sorted(ohlcv.ticker.unique()); print("kept", len(kept))
    ds.SEC_PIT_PATH = EXT_SEC; ds.TICKER_META_PATH = EXT_META
    ds.download_sec_pit_fundamentals(kept, force=True)

if __name__ == "__main__":
    main()
