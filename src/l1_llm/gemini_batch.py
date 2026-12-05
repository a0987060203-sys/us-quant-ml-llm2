"""L1: Free-Tier Google Gemini batched fact extractor with SQLite checkpointing & resume."""

from __future__ import annotations

import json
import logging
import os
import random
import sqlite3
import time
from typing import Literal

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.config import (
    GEMINI_MODEL_CANDIDATES,
    LLM_BATCH_SIZE,
    SQLITE_CACHE_PATH,
    TRIGGERED_EVENTS_PATH,
)
from src.l1_llm.masking import TextMasker

logger = logging.getLogger(__name__)

CatalystType = Literal[
    "earnings_beat_raise",
    "product_or_contract",
    "ma_or_restructuring",
    "macro_sector",
    "noise",
]
GuidanceDir = Literal["up", "down", "neutral", "none"]


class EventFactItem(BaseModel):
    event_id: str
    catalyst_type: CatalystType
    sentiment_polarity: int = Field(ge=-1, le=1)
    guidance_direction: GuidanceDir
    red_flag_dilution_or_cut: bool
    novelty_score: int = Field(ge=1, le=5)


SYSTEM_PROMPT = """You are an objective financial event classifier extracting structured facts ONLY from the provided masked event digests.
Rules:
1. NEVER predict future stock prices, returns, or give buy/sell/hold advice.
2. Rely ONLY on the literal facts in each digest. Company names are masked as [CORP] and years/dates as [YEAR]/[DATE].
3. Return a JSON array with EXACTLY one object per input event_id, matching these fields:
   - "event_id": exact string ID from input
   - "catalyst_type": one of ["earnings_beat_raise", "product_or_contract", "ma_or_restructuring", "macro_sector", "noise"]
     * earnings_beat_raise: quarterly/annual earnings/revenue results, EPS beat/miss, guidance raise/cut, margin surprise
     * product_or_contract: FDA approval/trial, contract win, product launch, partnership, patent/licensing
     * ma_or_restructuring: merger, acquisition, buyout, spinoff, divestiture, restructuring, layoffs, CEO/CFO change, capital offering/buyback
     * macro_sector: macro data, sector-wide regulation, peer read-through, commodity/rate news
     * noise: generic market wrap, analyst target tweak without new catalyst, routine commentary, clickbait
   - "sentiment_polarity": -1 (negative/bearish fact), 0 (neutral/mixed), or 1 (positive/bullish fact)
   - "guidance_direction": "up", "down", "neutral", or "none" (only if forward outlook/guidance is mentioned)
   - "red_flag_dilution_or_cut": true ONLY if digest mentions equity dilution/share offering/convertible issue, guidance cut, dividend cut, earnings miss, SEC probe/fraud, recall, bankruptcy/default, or major warning; else false
   - "novelty_score": integer 1 (routine/recycled) to 5 (major unexpected fundamental catalyst)
"""


def _init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS llm_facts (
            event_id TEXT PRIMARY KEY,
            ticker TEXT NOT NULL,
            effective_date TEXT NOT NULL,
            masked_digest TEXT NOT NULL,
            catalyst_type TEXT NOT NULL,
            sentiment_polarity INTEGER NOT NULL,
            guidance_direction TEXT NOT NULL,
            red_flag_dilution_or_cut INTEGER NOT NULL,
            novelty_score INTEGER NOT NULL,
            model_name TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS api_call_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_idx INTEGER NOT NULL,
            model_name TEXT NOT NULL,
            n_items INTEGER NOT NULL,
            n_saved INTEGER NOT NULL,
            prompt_tokens INTEGER,
            output_tokens INTEGER,
            latency_sec REAL,
            status TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit()


def _detect_available_model(client: genai.Client) -> str:
    for candidate in GEMINI_MODEL_CANDIDATES:
        try:
            resp = client.models.generate_content(
                model=candidate,
                contents='Return JSON: [{"ok": true}]',
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            if resp.text:
                logger.info("Selected Gemini Free-Tier model: %s", candidate)
                return candidate
        except Exception as exc:
            logger.info("Model %s unavailable (%s); trying next candidate.", candidate, str(exc)[:120])
    raise RuntimeError(f"No working Gemini Lite model found among {GEMINI_MODEL_CANDIDATES}")


def _call_batch_with_retry(
    client: genai.Client,
    model_name: str,
    batch_rows: list[tuple[str, str]],
    max_retries: int = 8,
) -> tuple[list[EventFactItem], int, int, float]:
    lines = [f"{i+1}. ID={eid} | DIGEST={txt}" for i, (eid, txt) in enumerate(batch_rows)]
    user_prompt = (
        f"Classify all {len(batch_rows)} masked financial event digests below into a JSON array:\n\n"
        + "\n".join(lines)
    )

    for attempt in range(max_retries):
        t0 = time.time()
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=list[EventFactItem],
                ),
            )
            dt = time.time() - t0
            usage = getattr(resp, "usage_metadata", None)
            p_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            o_tok = int(getattr(usage, "candidates_token_count", 0) or 0)

            parsed = getattr(resp, "parsed", None)
            items: list[EventFactItem] = []
            raw_list = parsed if parsed else []
            if not raw_list and resp.text:
                raw_json = json.loads(resp.text)
                if isinstance(raw_json, dict) and "items" in raw_json:
                    raw_json = raw_json["items"]
                if isinstance(raw_json, list):
                    raw_list = raw_json

            for obj in raw_list:
                try:
                    if isinstance(obj, EventFactItem):
                        it = obj
                    elif isinstance(obj, dict):
                        it = EventFactItem(**obj)
                    else:
                        continue
                    # Normalize sentiment strictly to -1, 0, 1
                    pol = 1 if it.sentiment_polarity > 0 else (-1 if it.sentiment_polarity < 0 else 0)
                    it.sentiment_polarity = pol
                    items.append(it)
                except Exception:
                    continue

            if not items and batch_rows:
                raise ValueError("Empty parsed list returned by Gemini")
            return items, p_tok, o_tok, dt
        except Exception as exc:
            msg = str(exc)
            wait_s = min(90.0, 3.0 * (2**attempt) + random.uniform(0.3, 1.5))
            logger.warning(
                "Gemini batch attempt %d/%d error (%s); backing off %.1fs...",
                attempt + 1,
                max_retries,
                msg[:180],
                wait_s,
            )
            time.sleep(wait_s)

    raise RuntimeError(f"Gemini batch failed after {max_retries} attempts.")


def run_gemini_extraction(
    events_df: pd.DataFrame | None = None,
    batch_size: int = LLM_BATCH_SIZE,
    sleep_between_calls: float = 0.35,
    max_batches: int = 0,
) -> pd.DataFrame:
    """Extract structured objective facts via batched Gemini API calls with SQLite resume."""
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing from environment / .env.")

    if events_df is None:
        events_df = pd.read_parquet(TRIGGERED_EVENTS_PATH)

    SQLITE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(SQLITE_CACHE_PATH)
    _init_db(conn)

    masker = TextMasker()
    events_df = events_df.copy()
    events_df["masked_digest"] = [
        masker.mask_text(txt, tk)
        for txt, tk in zip(events_df["digest_raw"], events_df["ticker"])
    ]

    existing_ids = {
        row[0] for row in conn.execute("SELECT event_id FROM llm_facts").fetchall()
    }
    pending = events_df[~events_df["event_id"].isin(existing_ids)].copy()
    logger.info(
        "SQLite cache status: %d/%d already parsed; %d pending (~%d batches at batch_size=%d).",
        len(existing_ids),
        len(events_df),
        len(pending),
        (len(pending) + batch_size - 1) // batch_size if len(pending) else 0,
        batch_size,
    )

    if not pending.empty:
        client = genai.Client(api_key=api_key)
        model_name = _detect_available_model(client)
        pending_lookup = pending.set_index("event_id").to_dict(orient="index")
        batch_counter = 0

        for pass_num in range(1, 4):
            curr_done = {r[0] for r in conn.execute("SELECT event_id FROM llm_facts").fetchall()}
            todo_df = pending[~pending["event_id"].isin(curr_done)]
            if todo_df.empty or (max_batches > 0 and batch_counter >= max_batches):
                break
            logger.info("Gemini extraction pass %d: %d remaining events.", pass_num, len(todo_df))
            rows_list = list(zip(todo_df["event_id"], todo_df["masked_digest"]))

            for i in range(0, len(rows_list), batch_size):
                if max_batches > 0 and batch_counter >= max_batches:
                    logger.info("Reached max_batches=%d limit cleanly; checkpoint saved.", max_batches)
                    break
                batch = rows_list[i : i + batch_size]
                batch_counter += 1
                valid_ids = {eid for eid, _ in batch}
                items, p_tok, o_tok, dt = _call_batch_with_retry(client, model_name, batch)

                saved_n = 0
                for it in items:
                    if it.event_id not in valid_ids:
                        continue
                    meta = pending_lookup[it.event_id]
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO llm_facts (
                            event_id, ticker, effective_date, masked_digest,
                            catalyst_type, sentiment_polarity, guidance_direction,
                            red_flag_dilution_or_cut, novelty_score, model_name
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            it.event_id,
                            meta["ticker"],
                            pd.Timestamp(meta["effective_date"]).strftime("%Y-%m-%d"),
                            meta["masked_digest"],
                            it.catalyst_type,
                            int(it.sentiment_polarity),
                            it.guidance_direction,
                            1 if it.red_flag_dilution_or_cut else 0,
                            int(it.novelty_score),
                            model_name,
                        ),
                    )
                    saved_n += 1

                conn.execute(
                    """
                    INSERT INTO api_call_log (
                        batch_idx, model_name, n_items, n_saved,
                        prompt_tokens, output_tokens, latency_sec, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (batch_counter, model_name, len(batch), saved_n, p_tok, o_tok, dt, "ok"),
                )
                conn.commit()
                if batch_counter % 15 == 0 or i + batch_size >= len(rows_list):
                    tot_cached = conn.execute("SELECT COUNT(*) FROM llm_facts").fetchone()[0]
                    logger.info(
                        "Batch %d saved %d/%d items (%.2fs). Total cached: %d/%d",
                        batch_counter,
                        saved_n,
                        len(batch),
                        dt,
                        tot_cached,
                        len(events_df),
                    )
                time.sleep(sleep_between_calls)

    facts_df = pd.read_sql_query("SELECT * FROM llm_facts", conn)
    facts_df["effective_date"] = pd.to_datetime(facts_df["effective_date"]).dt.normalize()
    facts_df["red_flag_dilution_or_cut"] = facts_df["red_flag_dilution_or_cut"].astype(bool)
    conn.close()
    return facts_df


def load_llm_facts_and_stats() -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    """Load cached LLM facts and API call telemetry from SQLite."""
    conn = sqlite3.connect(SQLITE_CACHE_PATH)
    facts_df = pd.read_sql_query("SELECT * FROM llm_facts", conn)
    facts_df["effective_date"] = pd.to_datetime(facts_df["effective_date"]).dt.normalize()
    facts_df["red_flag_dilution_or_cut"] = facts_df["red_flag_dilution_or_cut"].astype(bool)

    stats_row = conn.execute(
        """
        SELECT
            COUNT(*) as api_calls,
            COALESCE(SUM(prompt_tokens), 0) as total_prompt_tokens,
            COALESCE(SUM(output_tokens), 0) as total_output_tokens,
            COALESCE(SUM(latency_sec), 0.0) as total_api_latency_sec,
            COALESCE(MAX(model_name), 'unknown') as model_name
        FROM api_call_log
        """
    ).fetchone()
    conn.close()
    stats = {
        "api_calls": int(stats_row[0]),
        "total_prompt_tokens": int(stats_row[1]),
        "total_output_tokens": int(stats_row[2]),
        "total_api_latency_sec": float(stats_row[3]),
        "model_name": str(stats_row[4]),
    }
    return facts_df, stats


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-batches", type=int, default=0)
    args = parser.parse_args()
    run_gemini_extraction(max_batches=args.max_batches)
