import json
import os
import time

import requests
import pandas as pd

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

# -----------------------------
# Config
# -----------------------------
URL = "https://gamma-api.polymarket.com/events"
# Gamma /events appears to cap limit at 500. Use 500 to avoid false "last page".
LIMIT = 500
TAG_ID = 745  # NBA
REQUIRED_TAG_IDS = {"745", "1", "100639", "28"}
CHECKPOINT_EVERY = 20000  # events scanned

CHECKPOINT_PATH = "checkpoint_nba_events_v2.json"
PARQUET_PATH = os.path.join("data", "nba_events.parquet")

TIMEOUT_S = 30


def _normalize_events_response(data):
    if isinstance(data, list):
        return [d for d in data if isinstance(d, dict)]
    if isinstance(data, dict):
        for key in ("data", "events", "results"):
            v = data.get(key)
            if isinstance(v, list):
                return [d for d in v if isinstance(d, dict)]
    return []


def _extract_next_cursor(data):
    if not isinstance(data, dict):
        return None
    for key in ("nextCursor", "next_cursor", "cursor", "next"):
        v = data.get(key)
        if isinstance(v, str) and v:
            return v
    return None


def _load_checkpoint(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return None


def _save_checkpoint(path, *, offset, cursor, scanned_count, filtered_count):
    payload = {
        "offset": offset,
        "cursor": cursor,
        "scanned_count": scanned_count,
        "filtered_count": filtered_count,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def _append_parquet(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df_new = pd.json_normalize(rows)

    if os.path.exists(path):
        # Simple (but memory heavy) append: read + concat + write
        df_existing = pd.read_parquet(path)
        df_all = pd.concat([df_existing, df_new], ignore_index=True)
        df_all.to_parquet(path, index=False)
    else:
        df_new.to_parquet(path, index=False)


def main():
    filtered_events = []

    offset = 0
    cursor = None
    scanned_count = 0

    checkpoint = _load_checkpoint(CHECKPOINT_PATH)
    if checkpoint:
        offset = int(checkpoint.get("offset", 0) or 0)
        cursor = checkpoint.get("cursor")
        scanned_count = int(checkpoint.get("scanned_count", 0) or 0)
        print(f"Resuming from checkpoint: offset={offset}, cursor={cursor}, scanned={scanned_count}")

    next_checkpoint = ((scanned_count // CHECKPOINT_EVERY) + 1) * CHECKPOINT_EVERY

    pbar = None
    if tqdm is not None:
        pbar = tqdm(desc="Events scanned", unit="event", initial=scanned_count)

    while True:
        params = {"tag_id": TAG_ID, "limit": LIMIT}
        if cursor:
            params["cursor"] = cursor
        else:
            params["offset"] = offset
        response = requests.get(URL, params=params, timeout=TIMEOUT_S)
        response.raise_for_status()
        data = response.json()
        nba_events = _normalize_events_response(data)
        next_cursor = _extract_next_cursor(data)

        if not nba_events:
            print("No more results; stopping.")
            break

        for event in nba_events:
            tag_ids = {str(tag.get("id")) for tag in event.get("tags", []) if isinstance(tag, dict)}
            if REQUIRED_TAG_IDS.issubset(tag_ids):
                filtered_events.append(event)

        scanned_count += len(nba_events)
        if next_cursor:
            cursor = next_cursor
        else:
            cursor = None
            # Offset paging: advance by actual batch size to avoid skipping
            offset += len(nba_events)

        if pbar is not None:
            pbar.update(len(nba_events))
        else:
            print(f"Scanned {scanned_count} events (offset={offset})")

        if scanned_count >= next_checkpoint:
            print(f"Checkpoint at {scanned_count} events; saving...")
            _append_parquet(PARQUET_PATH, filtered_events)
            _save_checkpoint(
                CHECKPOINT_PATH,
                offset=offset,
                cursor=cursor,
                scanned_count=scanned_count,
                filtered_count=len(filtered_events),
            )
            filtered_events = []  # free memory
            next_checkpoint += CHECKPOINT_EVERY

        if not next_cursor and len(nba_events) < LIMIT:
            print("Last page (batch < limit); stopping.")
            break

    # final flush if any
    if filtered_events:
        print("Final save...")
        _append_parquet(PARQUET_PATH, filtered_events)
        _save_checkpoint(
            CHECKPOINT_PATH,
            offset=offset,
            cursor=cursor,
            scanned_count=scanned_count,
            filtered_count=len(filtered_events),
        )

    if pbar is not None:
        pbar.close()


if __name__ == "__main__":
    main()
