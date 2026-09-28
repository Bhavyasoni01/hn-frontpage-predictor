from datetime import datetime, timezone
from urllib.parse import urlparse

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ASK_HN_DOMAIN,
    FEATURE_COLS,
    LOGREG_CLASS_WEIGHT,
    LOGREG_MAX_ITER,
    RANDOM_SEED,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
)


def extract_domain(url: object) -> str:
    """Extract registered domain or hostname from URL, falling back to ask_hn."""
    if url is None or pd.isna(url):
        return ASK_HN_DOMAIN
    s = str(url).strip()
    if not s:
        return ASK_HN_DOMAIN
    if "://" not in s:
        s = "http://" + s
    try:
        parsed = urlparse(s)
        netloc = (parsed.netloc or parsed.path).split(":")[0].lower()
        netloc = netloc.removeprefix("www.")
        return netloc if netloc else ASK_HN_DOMAIN
    except ValueError:
        return ASK_HN_DOMAIN


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transform raw submission dataframe into the required feature dataframe."""
    features = pd.DataFrame(index=df.index)

    # 1. title text
    features["title"] = df["title"].fillna("").astype(str)

    # 2. domain from url
    if "url" in df.columns:
        features["domain"] = df["url"].apply(extract_domain)
    elif "domain" in df.columns:
        features["domain"] = df["domain"].fillna(ASK_HN_DOMAIN).astype(str)
    else:
        features["domain"] = ASK_HN_DOMAIN

    # 3. hour_utc and dayofweek from created_at_i or explicit fields
    now_utc = datetime.now(timezone.utc)
    if "created_at_i" in df.columns and df["created_at_i"].notna().any():
        dt_series = pd.to_datetime(df["created_at_i"], unit="s", utc=True)
        features["hour_utc"] = dt_series.dt.hour.fillna(now_utc.hour).astype(int)
        features["dayofweek"] = dt_series.dt.dayofweek.fillna(now_utc.weekday()).astype(int)
    else:
        if "hour_utc" in df.columns:
            features["hour_utc"] = df["hour_utc"].fillna(now_utc.hour).astype(int)
        else:
            features["hour_utc"] = now_utc.hour

        if "dayofweek" in df.columns:
            features["dayofweek"] = df["dayofweek"].fillna(now_utc.weekday()).astype(int)
        else:
            features["dayofweek"] = now_utc.weekday()

    # 4. title_len_chars and title_word_count
    features["title_len_chars"] = features["title"].str.len().astype(int)
    features["title_word_count"] = features["title"].apply(lambda t: len(t.split())).astype(int)

    # 5. is_ask (url is null or ask_hn) and is_show_hn (starts with Show HN)
    if "url" in df.columns:
        features["is_ask"] = (
            df["url"].isna() | (df["url"].astype(str).str.strip() == "")
        ).astype(int)
    elif "is_ask" in df.columns:
        features["is_ask"] = df["is_ask"].astype(int)
    else:
        features["is_ask"] = (features["domain"] == ASK_HN_DOMAIN).astype(int)

    features["is_show_hn"] = features["title"].str.startswith("Show HN").astype(int)

    return features[FEATURE_COLS]


def build_pipeline() -> Pipeline:
    """Build ColumnTransformer + LogisticRegression pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "title_tfidf",
                TfidfVectorizer(
                    ngram_range=TFIDF_NGRAM_RANGE,
                    max_features=TFIDF_MAX_FEATURES,
                    min_df=TFIDF_MIN_DF,
                    lowercase=True,
                ),
                "title",
            ),
            (
                "domain_ohe",
                OneHotEncoder(handle_unknown="ignore"),
                ["domain"],
            ),
            (
                "numeric_scaler",
                StandardScaler(),
                ["hour_utc", "dayofweek", "title_len_chars", "title_word_count"],
            ),
            (
                "passthrough_flags",
                "passthrough",
                ["is_ask", "is_show_hn"],
            ),
        ]
    )

    classifier = LogisticRegression(
        class_weight=LOGREG_CLASS_WEIGHT,
        max_iter=LOGREG_MAX_ITER,
        random_state=RANDOM_SEED,
    )

    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])
