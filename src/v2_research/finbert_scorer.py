"""Stage-2 Local FinBERT Sentiment Scorer for Anti-Memorization Masked Event Digests."""

from __future__ import annotations

import argparse
import logging
import re
import sqlite3
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import CACHE_DIR, SQLITE_CACHE_PATH

logger = logging.getLogger(__name__)

FINBERT_MODEL_NAME = "ProsusAI/finbert"
FINBERT_CACHE_PATH = CACHE_DIR / "finbert_events.parquet"


def clean_masked_digest_for_finbert(text: str) -> str:
    """Replace anti-memorization placeholders with neutral English tokens (no company/date leaks)."""
    s = str(text or "")
    s = re.sub(r"\[CORP\]", "Company", s)
    s = re.sub(r"\[YEAR\]", "year", s)
    s = re.sub(r"\[DATE\]", "date", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def score_texts_finbert(
    texts: Iterable[str],
    model_name: str = FINBERT_MODEL_NAME,
    batch_size: int = 64,
    max_length: int = 80,
    num_threads: int = 2,
    tokenizer=None,
    model=None,
) -> pd.DataFrame:
    """Run deterministic length-bucketed CPU FP32 inference with ProsusAI/finbert."""
    text_list = [clean_masked_digest_for_finbert(t) for t in texts]
    n = len(text_list)
    if n == 0:
        return pd.DataFrame(columns=["fb_pos", "fb_neg", "fb_neu", "fb_net"])

    torch.set_num_threads(num_threads)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    if model is None:
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model.eval()

    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    pos_idx = next(i for i, lbl in id2label.items() if "pos" in lbl)
    neg_idx = next(i for i, lbl in id2label.items() if "neg" in lbl)
    neu_idx = next(i for i, lbl in id2label.items() if "neu" in lbl)

    # Sort by char length to minimize padding overhead (exact invariance per sequence)
    order = sorted(range(n), key=lambda i: len(text_list[i]))
    all_probs = np.zeros((n, len(id2label)), dtype=float)

    with torch.inference_mode():
        for start in range(0, n, batch_size):
            idx_chunk = order[start : start + batch_size]
            batch = [text_list[i] for i in idx_chunk]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            for row_i, orig_i in enumerate(idx_chunk):
                all_probs[orig_i] = probs[row_i]

    fb_pos = all_probs[:, pos_idx].astype(float)
    fb_neg = all_probs[:, neg_idx].astype(float)
    fb_neu = all_probs[:, neu_idx].astype(float)
    return pd.DataFrame(
        {
            "fb_pos": fb_pos,
            "fb_neg": fb_neg,
            "fb_neu": fb_neu,
            "fb_net": fb_pos - fb_neg,
        }
    )


def build_and_cache_finbert_events(
    force: bool = False,
    max_items: int | None = None,
    chunk_save_size: int = 640,
    sqlite_path: Path = SQLITE_CACHE_PATH,
    cache_path: Path = FINBERT_CACHE_PATH,
) -> pd.DataFrame:
    """Score masked Gemini event digests with FinBERT using incremental parquet checkpointing."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(sqlite_path)
    events = pd.read_sql_query(
        "SELECT event_id, ticker, effective_date, masked_digest "
        "FROM llm_facts ORDER BY effective_date, event_id",
        con,
    )
    con.close()
    events["effective_date"] = pd.to_datetime(events["effective_date"]).dt.normalize().astype("datetime64[ns]")

    if not force and cache_path.exists():
        existing = pd.read_parquet(cache_path)
        existing["effective_date"] = pd.to_datetime(existing["effective_date"]).dt.normalize().astype("datetime64[ns]")
        done_ids = set(existing["event_id"].astype(str))
    else:
        existing = pd.DataFrame(columns=["event_id", "ticker", "effective_date", "fb_pos", "fb_neg", "fb_neu", "fb_net"])
        done_ids = set()

    todo = events[~events["event_id"].astype(str).isin(done_ids)].reset_index(drop=True)
    if todo.empty:
        logger.info("All %d FinBERT event digests already cached at %s", len(existing), cache_path)
        return existing.sort_values(["effective_date", "event_id"]).reset_index(drop=True)

    if max_items is not None:
        todo = todo.iloc[:max_items].reset_index(drop=True)

    logger.info("Loading %s for %d pending digests (%d cached)...", FINBERT_MODEL_NAME, len(todo), len(existing))
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(FINBERT_MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL_NAME)
    model.eval()

    acc = existing
    t0 = time.time()
    for start in range(0, len(todo), chunk_save_size):
        sub = todo.iloc[start : start + chunk_save_size].reset_index(drop=True)
        scores = score_texts_finbert(
            sub["masked_digest"].tolist(),
            tokenizer=tokenizer,
            model=model,
            batch_size=64,
            max_length=80,
            num_threads=2,
        )
        part = pd.concat(
            [sub[["event_id", "ticker", "effective_date"]], scores],
            axis=1,
        )
        acc = (
            pd.concat([acc, part], ignore_index=True)
            .drop_duplicates(subset=["event_id"], keep="last")
            .sort_values(["effective_date", "event_id"])
            .reset_index(drop=True)
        )
        acc.to_parquet(cache_path, index=False)
        done_now = start + len(sub)
        logger.info(
            "FinBERT checkpoint: %d / %d batch items (%d / %d total) in %.1fs",
            done_now,
            len(todo),
            len(acc),
            len(events),
            time.time() - t0,
        )

    return acc


if __name__ == "__main__":
    from sklearn.metrics import roc_auc_score

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-items", type=int, default=None)
    args = parser.parse_args()

    df = build_and_cache_finbert_events(force=args.force, max_items=args.max_items)
    con = sqlite3.connect(SQLITE_CACHE_PATH)
    gem = pd.read_sql_query(
        "SELECT event_id, effective_date, sentiment_polarity, red_flag_dilution_or_cut FROM llm_facts WHERE effective_date <= '2015-12-31'",
        con,
    )
    con.close()
    gem["effective_date"] = pd.to_datetime(gem["effective_date"]).dt.normalize().astype("datetime64[ns]")
    is_m = gem.merge(df[["event_id", "fb_pos", "fb_neg", "fb_net"]], on="event_id", how="inner")
    if len(is_m) >= 50:
        y_pos = ((is_m["sentiment_polarity"] > 0) & (is_m["red_flag_dilution_or_cut"] == 0)).astype(int)
        y_neg = ((is_m["sentiment_polarity"] < 0) | (is_m["red_flag_dilution_or_cut"] == 1)).astype(int)
        print(
            f"IS (2010-2015, n={len(is_m)}) FinBERT vs Gemini AUC: "
            f"pos={roc_auc_score(y_pos, is_m['fb_pos']):.4f}, "
            f"neg/redflag={roc_auc_score(y_neg, is_m['fb_neg']):.4f}"
        )
