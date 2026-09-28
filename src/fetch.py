import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from src.config import (
    BACKOFF_FACTOR,
    HN_SEARCH_STORIES_URL,
    MAX_HITS_PER_PAGE,
    MAX_RETRIES,
    RANDOM_SEED,
    RAW_KEEP_FIELDS,
    RAW_STORIES_PATH,
    REQUEST_DELAY_SECONDS,
    SAMPLE_ROWS,
    SAMPLE_STORIES_PATH,
    SETTLED_AGE_SECONDS,
    TARGET_RAW_ROWS,
)


def fetch_stories(
    target_rows: int = TARGET_RAW_ROWS,
    max_created_at: int | None = None,
    delay_seconds: float = REQUEST_DELAY_SECONDS,
) -> pd.DataFrame:
    """Fetch settled HN stories from Algolia API using backward cursor pagination."""
    if max_created_at is None:
        cursor: int = int(time.time()) - SETTLED_AGE_SECONDS
    else:
        cursor = max_created_at

    collected_records: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    session = requests.Session()

    while len(seen_ids) < target_rows:
        params: dict[str, str | int] = {
            "tags": "story",
            "hitsPerPage": MAX_HITS_PER_PAGE,
            "numericFilters": f"created_at_i<{cursor}",
        }

        data: dict[str, object] | None = None
        for attempt in range(MAX_RETRIES):
            try:
                response = session.get(HN_SEARCH_STORIES_URL, params=params, timeout=15)
                if response.status_code == 429 or response.status_code >= 500:
                    wait_time = BACKOFF_FACTOR * (2**attempt)
                    time.sleep(wait_time)
                    continue
                response.raise_for_status()
                data = response.json()
                break
            except requests.RequestException:
                if attempt == MAX_RETRIES - 1:
                    raise
                time.sleep(BACKOFF_FACTOR * (2**attempt))

        if not data or "hits" not in data:
            break

        hits = data.get("hits")
        if not isinstance(hits, list) or not hits:
            break

        batch_min_created: int | None = None
        for hit in hits:
            if not isinstance(hit, dict):
                continue

            created_at_i = hit.get("created_at_i")
            if isinstance(created_at_i, int) and (
                batch_min_created is None or created_at_i < batch_min_created
            ):
                batch_min_created = created_at_i

            # Filter: points must not be null (dead/deleted stories)
            points = hit.get("points")
            if points is None:
                continue

            title = hit.get("title")
            if not title:
                continue

            obj_id = str(hit.get("objectID", ""))
            if not obj_id or obj_id in seen_ids:
                continue

            record: dict[str, object] = {field: hit.get(field) for field in RAW_KEEP_FIELDS}
            collected_records.append(record)
            seen_ids.add(obj_id)

            if len(seen_ids) >= target_rows:
                break

        if batch_min_created is None:
            break

        if batch_min_created >= cursor:
            cursor = batch_min_created - 1
        else:
            cursor = batch_min_created

        time.sleep(delay_seconds)

    df = pd.DataFrame(collected_records)
    if not df.empty:
        df = df.drop_duplicates(subset=["objectID"]).reset_index(drop=True)
    return df


def save_stories(
    df: pd.DataFrame,
    output_path: Path,
    sample_path: Path | None = None,
    sample_rows: int = SAMPLE_ROWS,
    random_seed: int = RANDOM_SEED,
    append: bool = False,
) -> None:
    """Save raw stories to CSV and optionally save a sample subset."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if append and output_path.exists():
        existing_df = pd.read_csv(output_path)
        combined_df = (
            pd.concat([existing_df, df], ignore_index=True)
            .drop_duplicates(subset=["objectID"])
            .reset_index(drop=True)
        )
    else:
        combined_df = df

    combined_df.to_csv(output_path, index=False)

    if sample_path is not None and not combined_df.empty:
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        sample_n = min(len(combined_df), sample_rows)
        sample_df = combined_df.sample(n=sample_n, random_state=random_seed)
        sample_df.to_csv(sample_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch settled stories from HN Algolia API.")
    parser.add_argument(
        "--target-rows",
        type=int,
        default=TARGET_RAW_ROWS,
        help="Number of rows to collect.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RAW_STORIES_PATH,
        help="Output path for raw stories CSV.",
    )
    parser.add_argument(
        "--sample-output",
        type=Path,
        default=SAMPLE_STORIES_PATH,
        help="Output path for sample stories CSV.",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=SAMPLE_ROWS,
        help="Number of rows in the sample CSV.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append new stories to existing output file if present.",
    )
    args = parser.parse_args()

    df = fetch_stories(target_rows=args.target_rows)
    row_count = len(df)
    if row_count == 0:
        print("No stories fetched.")
        return

    min_ts = df["created_at_i"].min()
    max_ts = df["created_at_i"].max()
    min_date = datetime.fromtimestamp(min_ts, tz=timezone.utc).isoformat()
    max_date = datetime.fromtimestamp(max_ts, tz=timezone.utc).isoformat()
    positives = (df["points"] >= 50).sum()
    fraction_positives = positives / row_count

    print(f"Row count: {row_count}")
    print(f"Date range: {min_date} to {max_date}")
    print(f"Fraction points >= 50: {fraction_positives:.4f} ({positives}/{row_count})")

    # Regenerating the sample on an --append run would resample from the grown pool and
    # silently invalidate the committed sample that the tests and committed model rely on.
    sample_path = None if args.append else args.sample_output

    save_stories(
        df=df,
        output_path=args.output,
        sample_path=sample_path,
        sample_rows=args.sample_rows,
        append=args.append,
    )
    print(f"Saved raw data to {args.output}")
    if sample_path is not None:
        print(f"Saved sample data to {sample_path}")
    else:
        print("Append run: left the committed sample untouched.")


if __name__ == "__main__":
    main()
