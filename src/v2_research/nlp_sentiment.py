"""Stage-1 Causal Dense Financial NLP: Lexicon + Chronologically Distilled Dual-Teacher Student."""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Deterministic Stage-1A Financial Headline Lexicon (strictly row-local, zero lookahead)
POS_LEX_RE = re.compile(
    r"\b(?:"
    r"beats?|topping|topp(?:ed|ing)|exceeds?|exceeded|tops?\s+est|outperforms?|"
    r"rais(?:e|es|ed|ing)|boosts?|boosted|hikes?|hiked|upside|upbeat|"
    r"upgrades?|upgraded|strong\s+buy|buy\s+rating|overweight|"
    r"surges?|surged|soars?|soared|jumps?|jumped|rallies|rallied|"
    r"record\s+(?:high|revenue|earnings|sales|profit|quarter)|"
    r"fda\s+approv(?:al|es|ed)|approv(?:ed|al)\s+by\s+fda|breakthrough|"
    r"contract|award(?:ed)?|partnership|collaboration|"
    r"buyback|repurchase|dividend\s+(?:hike|increase)|raises\s+dividend|"
    r"accretive|expand(?:s|ed|ing)\s+margin|strong\s+demand"
    r")\b",
    re.IGNORECASE,
)

NEG_LEX_RE = re.compile(
    r"\b(?:"
    r"miss(?:es|ed)?|falls?\s+short|below\s+est|disappoints?|disappointing|weak(?:er|ness)?|"
    r"cuts?|slashing|slashes?|slashed|lowers?|lowered|trims?|trimmed|downside|"
    r"downgrades?|downgraded|underperform|underweight|sell\s+rating|"
    r"plunges?|plunged|tumbles?|tumbled|slumps?|slumped|sinks?|sank|drops?\s+on|plummets?|"
    r"sec\s+(?:probe|investigation)|investigation|subpoena|lawsuit|litigation|antitrust|fraud|"
    r"recalls?|recalled|warning|warns?|warned|"
    r"dilution|dilutive|secondary\s+offering|public\s+offering|stock\s+offering|convertible\s+notes|"
    r"layoffs?|job\s+cuts?|bankruptcy|chapter\s+11|defaults?|defaulted|"
    r"suspend(?:s|ed)?\s+dividend|cuts?\s+dividend|misses?\s+view"
    r")\b",
    re.IGNORECASE,
)

_MASK_TOKEN_RE = re.compile(r"\[(?:CORP|YEAR|DATE)\]", re.IGNORECASE)

DENSE_NLP_FEATURE_COLUMNS: list[str] = [
    "lex_mean_21d",
    "lex_mean_63d",
    "lex_neg_ratio_21d",
    "lex_neg_ratio_63d",
    "lex_sent_accel",
    "dis_sent_21d",
    "dis_sent_63d",
    "dis_neg_ratio_63d",
    "dis_sent_accel",
    "news_cnt_21d",
    "news_cnt_63d",
]


def _clean_for_tfidf(texts: Iterable[str]) -> list[str]:
    out: list[str] = []
    for t in texts:
        s = _MASK_TOKEN_RE.sub(" ", str(t or ""))
        out.append(s.lower())
    return out


def score_headline_lexicon(
    titles: pd.Series,
    snippets: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute purely row-local financial lexicon sentiment in [-1, 1] and neg indicator."""
    if snippets is not None:
        text = titles.fillna("").astype(str) + " " + snippets.fillna("").astype(str)
    else:
        text = titles.fillna("").astype(str)

    pos_hits = text.str.count(POS_LEX_RE).to_numpy(dtype=float)
    neg_hits = text.str.count(NEG_LEX_RE).to_numpy(dtype=float)
    tot = np.maximum(pos_hits + neg_hits, 1.0)
    lex_score = np.clip((pos_hits - neg_hits) / tot, -1.0, 1.0)
    lex_is_neg = (neg_hits > pos_hits).astype(float)
    return pd.DataFrame({"lex_score": lex_score, "lex_is_neg": lex_is_neg}, index=titles.index)


def score_news_distilled_causal(
    raw_news_df: pd.DataFrame,
    llm_facts_df: pd.DataFrame,
    finbert_df: pd.DataFrame | None = None,
    cutoff_date: pd.Timestamp | str | None = None,
    purge_calendar_days: int = 10,
    min_train_rows: int = 80,
) -> pd.DataFrame:
    """Score ALL raw news rows chronologically using Dual-Teacher (Gemini + FinBERT) Student TF-IDF.

    Guarantee: For year Y, the student classifiers M_Y are trained ONLY on teacher rows with
    `effective_date <= Y-01-01 - purge_calendar_days`, sorted deterministically by
    `["effective_date", "event_id"]`. Thus truncating inputs at any `cutoff_date` leaves
    every scored article up to `cutoff_date` bit-identical.
    """
    nws = raw_news_df.copy()
    nws["effective_date"] = pd.to_datetime(nws["effective_date"]).dt.normalize().astype("datetime64[ns]")
    if cutoff_date is not None:
        cut_ts = pd.Timestamp(cutoff_date).normalize()
        nws = nws[nws["effective_date"] <= cut_ts].copy()
    else:
        cut_ts = None

    if nws.empty:
        return pd.DataFrame(
            columns=["ticker", "effective_date", "lex_score", "lex_is_neg", "dis_p_pos", "dis_p_neg", "dis_net", "has_dis"]
        )

    lex_df = score_headline_lexicon(
        nws["title"],
        nws["snippet"] if "snippet" in nws.columns else None,
    )
    nws["lex_score"] = lex_df["lex_score"].to_numpy()
    nws["lex_is_neg"] = lex_df["lex_is_neg"].to_numpy()

    nws["dis_p_pos"] = np.nan
    nws["dis_p_neg"] = np.nan
    nws["dis_net"] = np.nan
    nws["has_dis"] = 0.0

    if llm_facts_df is None or llm_facts_df.empty:
        return nws[["ticker", "effective_date", "lex_score", "lex_is_neg", "dis_p_pos", "dis_p_neg", "dis_net", "has_dis"]]

    teacher = llm_facts_df.copy()
    teacher["effective_date"] = pd.to_datetime(teacher["effective_date"]).dt.normalize().astype("datetime64[ns]")
    if cut_ts is not None:
        teacher = teacher[teacher["effective_date"] <= cut_ts].copy()

    if "masked_digest" not in teacher.columns:
        teacher["masked_digest"] = teacher.get("catalyst_type", "").astype(str)
    if "event_id" not in teacher.columns:
        teacher["event_id"] = teacher["ticker"].astype(str) + "_" + teacher["effective_date"].dt.strftime("%Y%m%d")

    if finbert_df is not None and not finbert_df.empty and "event_id" in finbert_df.columns:
        fb_sub = finbert_df[["event_id", "fb_pos", "fb_neg", "fb_net"]].drop_duplicates(subset=["event_id"]).copy()
        teacher = teacher.merge(fb_sub, on="event_id", how="left")
    else:
        teacher["fb_pos"] = np.nan
        teacher["fb_neg"] = np.nan
        teacher["fb_net"] = np.nan

    teacher = teacher.sort_values(["effective_date", "event_id"]).drop_duplicates(subset=["event_id"], keep="last").reset_index(drop=True)

    # Dual-teacher targets: require consensus cleanliness where FinBERT is available
    gem_pos = (pd.to_numeric(teacher["sentiment_polarity"], errors="coerce").fillna(0) > 0) & (
        teacher["red_flag_dilution_or_cut"].astype(bool) == False
    )
    gem_neg = (pd.to_numeric(teacher["sentiment_polarity"], errors="coerce").fillna(0) < 0) | (
        teacher["red_flag_dilution_or_cut"].astype(bool) == True
    )
    has_fb = teacher["fb_neg"].notna()
    y_pos_all = np.where(has_fb, gem_pos & (teacher["fb_neg"].fillna(0.0) < 0.55), gem_pos).astype(int)
    y_neg_all = np.where(has_fb, gem_neg | (teacher["fb_neg"].fillna(0.0) >= 0.70), gem_neg).astype(int)
    teacher["_y_pos"] = y_pos_all
    teacher["_y_neg"] = y_neg_all

    nws["_year"] = nws["effective_date"].dt.year
    years = sorted(nws["_year"].unique().tolist())

    snip_series = nws["snippet"].fillna("").astype(str) if "snippet" in nws.columns else ""
    full_raw_text = nws["title"].fillna("").astype(str)
    if isinstance(snip_series, pd.Series):
        full_raw_text = np.where(snip_series.str.len() > 0, full_raw_text + " " + snip_series, full_raw_text)
        nws["_raw_text"] = full_raw_text
    else:
        nws["_raw_text"] = full_raw_text

    for yr in years:
        train_cutoff = pd.Timestamp(f"{yr}-01-01") - pd.Timedelta(days=purge_calendar_days)
        tr = teacher[teacher["effective_date"] <= train_cutoff]
        if len(tr) < min_train_rows:
            continue
        if tr["_y_pos"].nunique() < 2 or tr["_y_neg"].nunique() < 2:
            continue

        tr_texts = _clean_for_tfidf(tr["masked_digest"].tolist())
        vec = TfidfVectorizer(
            max_features=8000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=3,
            lowercase=False,
        )
        X_tr = vec.fit_transform(tr_texts)
        clf_pos = LogisticRegression(C=1.0, max_iter=500, random_state=42)
        clf_neg = LogisticRegression(C=1.0, max_iter=500, random_state=42)
        clf_pos.fit(X_tr, tr["_y_pos"].to_numpy(dtype=int))
        clf_neg.fit(X_tr, tr["_y_neg"].to_numpy(dtype=int))

        yr_mask = nws["_year"] == yr
        te_texts = [str(s).lower() for s in nws.loc[yr_mask, "_raw_text"].tolist()]
        X_te = vec.transform(te_texts)
        p_pos = clf_pos.predict_proba(X_te)[:, 1]
        p_neg = clf_neg.predict_proba(X_te)[:, 1]

        nws.loc[yr_mask, "dis_p_pos"] = p_pos
        nws.loc[yr_mask, "dis_p_neg"] = p_neg
        nws.loc[yr_mask, "dis_net"] = p_pos - p_neg
        nws.loc[yr_mask, "has_dis"] = 1.0

    return nws[["ticker", "effective_date", "lex_score", "lex_is_neg", "dis_p_pos", "dis_p_neg", "dis_net", "has_dis"]]


def aggregate_dense_news_sentiment(
    panel_index_df: pd.DataFrame,
    scored_news_df: pd.DataFrame,
    cutoff_date: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Aggregate scored articles into causal 21d/63d rolling features per (ticker, date)."""
    base = panel_index_df[["ticker", "date"]].copy()
    base["date"] = pd.to_datetime(base["date"]).dt.normalize().astype("datetime64[ns]")

    sc = scored_news_df.copy()
    if not sc.empty:
        sc["effective_date"] = pd.to_datetime(sc["effective_date"]).dt.normalize().astype("datetime64[ns]")

    if cutoff_date is not None:
        cut_ts = pd.Timestamp(cutoff_date).normalize()
        base = base[base["date"] <= cut_ts].copy()
        if not sc.empty:
            sc = sc[sc["effective_date"] <= cut_ts].copy()

    if sc.empty:
        out = base.copy()
        for c in DENSE_NLP_FEATURE_COLUMNS:
            out[c] = np.nan if c.startswith("dis_") else 0.0
        return out

    sc["_one"] = 1.0
    sc["_dis_net_fill"] = sc["dis_net"].fillna(0.0)
    sc["_dis_is_neg"] = (sc["dis_p_neg"] >= 0.55).astype(float).fillna(0.0)
    sc["_has_dis"] = sc["has_dis"].fillna(0.0)

    daily = (
        sc.groupby(["ticker", "effective_date"], as_index=False)
        .agg(
            n_art=("_one", "sum"),
            sum_lex=("lex_score", "sum"),
            sum_lex_neg=("lex_is_neg", "sum"),
            sum_dis_net=("_dis_net_fill", "sum"),
            sum_dis_neg=("_dis_is_neg", "sum"),
            n_dis=("_has_dis", "sum"),
        )
        .rename(columns={"effective_date": "date"})
    )

    merged = base.merge(daily, on=["ticker", "date"], how="left")
    for col in ["n_art", "sum_lex", "sum_lex_neg", "sum_dis_net", "sum_dis_neg", "n_dis"]:
        merged[col] = merged[col].fillna(0.0)
    merged = merged.sort_values(["ticker", "date"]).reset_index(drop=True)

    sum_cols = ["n_art", "sum_lex", "sum_lex_neg", "sum_dis_net", "sum_dis_neg", "n_dis"]
    frames: list[pd.DataFrame] = []
    for tk, grp in merged.groupby("ticker", sort=False):
        g = grp.sort_values("date").set_index("date")
        r21 = g[sum_cols].rolling("21D", closed="right").sum()
        r63 = g[sum_cols].rolling("63D", closed="right").sum()

        n21 = r21["n_art"].replace(0.0, np.nan)
        n63 = r63["n_art"].replace(0.0, np.nan)
        d21 = r21["n_dis"].replace(0.0, np.nan)
        d63 = r63["n_dis"].replace(0.0, np.nan)

        res = pd.DataFrame(
            {
                "ticker": tk,
                "date": g.index.to_numpy(),
                "lex_mean_21d": (r21["sum_lex"] / n21).to_numpy(),
                "lex_mean_63d": (r63["sum_lex"] / n63).to_numpy(),
                "lex_neg_ratio_21d": (r21["sum_lex_neg"] / n21).to_numpy(),
                "lex_neg_ratio_63d": (r63["sum_lex_neg"] / n63).to_numpy(),
                "dis_sent_21d": (r21["sum_dis_net"] / d21).to_numpy(),
                "dis_sent_63d": (r63["sum_dis_net"] / d63).to_numpy(),
                "dis_neg_ratio_63d": (r63["sum_dis_neg"] / d63).to_numpy(),
                "news_cnt_21d": r21["n_art"].to_numpy(),
                "news_cnt_63d": r63["n_art"].to_numpy(),
            }
        )
        res["lex_sent_accel"] = res["lex_mean_21d"] - res["lex_mean_63d"]
        res["dis_sent_accel"] = res["dis_sent_21d"] - res["dis_sent_63d"]
        frames.append(res)

    return pd.concat(frames, ignore_index=True)
