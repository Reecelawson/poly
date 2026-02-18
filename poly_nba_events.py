from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Callable, Dict, Iterable, List, Optional

import requests
from requests.adapters import HTTPAdapter

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

# -----------------------------
# Endpoints / constants
# -----------------------------
GAMMA_BASE = "https://gamma-api.polymarket.com"

# NBA discovery params
NBA_SERIES_ID = 10345
NBA_GAME_TAG_ID = 100639  # NOTE: this tag is not NBA-specific; do not use alone for filtering.
NBA_REQUIRED_TAG_NAMES = {"nba", "basketball", "games", "sports"}

# Default mainnet addresses (fallback if not found in event payload)
DEFAULT_CTF_EXCHANGE_ADDRESS = "0x4bFb41d5B3570DeFd03C39a9A4D8dE6Bd8B8982E"
DEFAULT_CONDITIONAL_TOKENS_ADDRESS = "0x4D97DCd97eC945f40cF65F87097ACe5EA0476045"
NBA_ADDRESSES_PATH = os.path.join(os.path.dirname(__file__), "data", "nba", "addresses.json")

TIMEOUT_S = 30
MAX_RETRIES = 6


# -----------------------------
# HTTP helpers
# -----------------------------
def _build_session() -> requests.Session:
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=20, pool_maxsize=20)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def get_json(
    session: requests.Session,
    url: str,
    params: Optional[Dict[str, Any]] = None,
    timeout_s: int = TIMEOUT_S,
) -> Any:
    params = params or {}
    last_err: Optional[Exception] = None
    for attempt in range(MAX_RETRIES):
        try:
            r = session.get(url, params=params, timeout=timeout_s)
            if r.status_code == 429:
                sleep_s = min(2**attempt, 30)
                time.sleep(sleep_s)
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last_err = e
            sleep_s = min(2**attempt, 30)
            time.sleep(sleep_s)
    raise RuntimeError(f"Failed GET {url} params={params}") from last_err


def _normalize_events_response(data: Any) -> List[dict]:
    if isinstance(data, list):
        return [d for d in data if isinstance(d, dict)]
    if isinstance(data, dict):
        for key in ("data", "events", "results"):
            v = data.get(key)
            if isinstance(v, list):
                return [d for d in v if isinstance(d, dict)]
    return []


def _extract_next_cursor(data: Any) -> Optional[str]:
    if not isinstance(data, dict):
        return None
    for key in ("nextCursor", "next_cursor", "cursor", "next"):
        v = data.get(key)
        if isinstance(v, str) and v:
            return v
    return None


def _iter_events_with_params(
    session: requests.Session,
    base_params: Dict[str, Any],
    limit: int,
    max_pages: Optional[int],
    verbose: bool,
    show_progress: bool,
    state: Optional[Dict[str, Any]] = None,
    on_page_done: Optional[Callable[[Dict[str, Any], int], None]] = None,
) -> Iterable[dict]:
    state = state or {}
    offset = int(state.get("offset", 0) or 0)
    cursor = state.get("cursor")
    page_idx = int(state.get("page_idx", 0) or 0)
    seen_cursors = set(state.get("seen_cursors", []) or [])

    pbar = None
    if show_progress and tqdm is not None:
        initial = int(state.get("scanned_count", 0) or 0)
        pbar = tqdm(total=None, desc="Events scanned", unit="event", initial=initial)

    try:
        while True:
            if max_pages is not None and page_idx >= max_pages:
                if verbose:
                    print("Reached max_pages; stopping.")
                break

            params = dict(base_params)
            params["limit"] = limit
            if cursor is not None:
                params["cursor"] = cursor
            else:
                params["offset"] = offset

            batch_raw = get_json(session, f"{GAMMA_BASE}/events", params=params)
            batch = _normalize_events_response(batch_raw)

            if not batch:
                if verbose:
                    print("No more results; stopping.")
                break

            for ev in batch:
                yield ev

            page_idx += 1
            if pbar is not None:
                pbar.update(len(batch))
                pbar.set_postfix(pages=page_idx, refresh=False)
            elif verbose and page_idx % 5 == 0:
                print(f"Fetched {page_idx * limit} events... (last batch {len(batch)})")

            next_cursor = _extract_next_cursor(batch_raw)
            if next_cursor:
                if next_cursor in seen_cursors:
                    break
                seen_cursors.add(next_cursor)
                cursor = next_cursor
            else:
                cursor = None

            last_page = cursor is None and len(batch) < limit
            if cursor is None:
                offset += limit
            else:
                # when cursor is used, offset is irrelevant
                offset = 0

            state.update(
                {
                    "offset": offset,
                    "cursor": cursor,
                    "page_idx": page_idx,
                    "seen_cursors": list(seen_cursors),
                }
            )
            if on_page_done is not None:
                on_page_done(state, len(batch))

            if last_page:
                if verbose:
                    print("Last page (batch < limit); stopping.")
                break
    finally:
        if pbar is not None:
            pbar.close()


# -----------------------------
# Fetch events
# -----------------------------
def fetch_all_past_nba_game_events(
    limit: int = 200,
    max_pages: Optional[int] = None,
    verbose: bool = True,
    show_progress: bool = True,
    session: Optional[requests.Session] = None,
) -> List[dict]:
    """
    Pulls closed NBA game events from Gamma API using cursor/offset paging.
    Tries fast server-side filters first, then falls back if ignored.
    """
    session = session or _build_session()

    base_params = {
        "closed": "true",
        "order": "endDate",
        "ascending": "false",
    }

    param_sets = [
        {**base_params, "seriesId": NBA_SERIES_ID},
        {**base_params, "series_id": NBA_SERIES_ID},
        # tagId fallback is intentionally last (tag 100639 is not NBA-specific)
        {**base_params, "tagId": NBA_GAME_TAG_ID},
    ]

    for params in param_sets:
        events = list(
            _iter_events_with_params(
                session,
                params,
                limit=limit,
                max_pages=max_pages,
                verbose=verbose,
                show_progress=show_progress,
            )
        )
        if events:
            return events

    return []


def iter_nba_events(
    limit: int = 200,
    max_pages: Optional[int] = None,
    verbose: bool = True,
    show_progress: bool = True,
    session: Optional[requests.Session] = None,
) -> Iterable[dict]:
    """
    Stream NBA events (faster + lower memory). Uses same server-side filters
    and client-side filtering as fetch_all_past_nba_game_events.
    """
    session = session or _build_session()

    base_params = {
        "closed": "true",
        "order": "endDate",
        "ascending": "false",
    }

    param_sets = [
        {**base_params, "seriesId": NBA_SERIES_ID},
        {**base_params, "series_id": NBA_SERIES_ID},
        # tagId fallback is intentionally last (tag 100639 is not NBA-specific)
        {**base_params, "tagId": NBA_GAME_TAG_ID},
    ]

    for params in param_sets:
        found_any = False
        for ev in _iter_events_with_params(
            session,
            params,
            limit=limit,
            max_pages=max_pages,
            verbose=verbose,
            show_progress=show_progress,
        ):
            found_any = True
            yield ev
        if found_any:
            break


def _save_checkpoint(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(payload, f)
    os.replace(tmp_path, path)


def _load_checkpoint(path: str) -> Optional[Dict[str, Any]]:
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return None


def _resolve_output_dir(output_path: Optional[str]) -> Optional[str]:
    if not output_path:
        return None
    if output_path.endswith(".parquet"):
        base = output_path[: -len(".parquet")]
        return f"{base}_parts"
    return output_path


def _write_parquet_part(out_dir: str, part_index: int, rows: List[Dict[str, Any]]) -> int:
    if not rows:
        return part_index
    os.makedirs(out_dir, exist_ok=True)
    import pandas as pd

    df = pd.DataFrame(rows)
    path = os.path.join(out_dir, f"part-{part_index:06d}.parquet")
    df.to_parquet(path, index=False)
    return part_index + 1


def _load_default_addresses() -> Dict[str, str]:
    if os.path.exists(NBA_ADDRESSES_PATH):
        try:
            with open(NBA_ADDRESSES_PATH, "r") as f:
                data = json.load(f)
            ctf = data.get("ctf_exchange_address") or DEFAULT_CTF_EXCHANGE_ADDRESS
            ct = data.get("conditional_tokens_address") or DEFAULT_CONDITIONAL_TOKENS_ADDRESS
            return {
                "ctf_exchange_address": ctf,
                "conditional_tokens_address": ct,
            }
        except Exception:
            pass
    return {
        "ctf_exchange_address": DEFAULT_CTF_EXCHANGE_ADDRESS,
        "conditional_tokens_address": DEFAULT_CONDITIONAL_TOKENS_ADDRESS,
    }


# -----------------------------
# Extractors / filters
# -----------------------------
def _extract_event_id(ev: dict) -> Optional[int]:
    v = ev.get("id")
    if isinstance(v, int):
        return v
    if isinstance(v, str):
        try:
            return int(v)
        except Exception:
            return None
    return None


def _extract_condition_id(m: dict) -> Optional[str]:
    for k in ("conditionId", "condition_id", "conditionID"):
        v = m.get(k)
        if v:
            return str(v)
    cond = m.get("condition")
    if isinstance(cond, dict):
        for k in ("id", "conditionId", "condition_id", "conditionID"):
            v = cond.get(k)
            if v:
                return str(v)
    return None


def _extract_outcomes(m: dict) -> List[str]:
    outs = m.get("outcomes")
    if isinstance(outs, str):
        s = outs.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                import json

                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(x) for x in parsed if x is not None]
            except Exception:
                pass
    if isinstance(outs, list):
        if outs and isinstance(outs[0], dict):
            mapped: List[str] = []
            for o in outs:
                if not isinstance(o, dict):
                    continue
                for k in ("name", "title", "outcome", "label"):
                    v = o.get(k)
                    if v:
                        mapped.append(str(v))
                        break
            if mapped:
                return mapped
        else:
            return [str(x) for x in outs if x is not None]
    toks = m.get("tokens")
    if isinstance(toks, list) and toks:
        mapped = []
        for t in toks:
            if not isinstance(t, dict):
                continue
            for k in ("outcome", "name", "title", "label"):
                v = t.get(k)
                if v:
                    mapped.append(str(v))
                    break
        if mapped:
            return mapped
    return []


def _looks_like_matchup(text: str) -> bool:
    t = text.lower()
    if " vs " in t or " v " in t or " v. " in t:
        return True
    if " @ " in t or " at " in t:
        return True
    if " beat " in t:
        return True
    return False


def _is_futures_or_prop_text(text: str) -> bool:
    t = text.lower()
    keywords = [
        "champion",
        "finals",
        "conference",
        "division",
        "season",
        "playoffs",
        "mvp",
        "award",
        "leader",
        "leaders",
        "retire",
        "retirement",
        "rookie",
        "draft",
        "all-star",
        "all star",
        "three pointers",
        "3 pointers",
        "per game",
    ]
    return any(k in t for k in keywords)


def _is_game_moneyline_market(m: dict) -> bool:
    outs = _extract_outcomes(m)
    if len(outs) != 2:
        return False
    if any(str(o).strip().upper() in {"OVER", "UNDER", "YES", "NO"} for o in outs):
        return False
    q = str(m.get("question") or m.get("title") or m.get("name") or "")
    if not _looks_like_matchup(q) and _is_futures_or_prop_text(q):
        return False
    return True


def _pick_moneyline_market(ev: dict) -> Optional[dict]:
    mkts = ev.get("markets") or []
    if not mkts:
        return None

    preferred = {"MONEYLINE", "MONEY_LINE", "MATCH_WINNER", "WINNER"}

    def _usable_market(m: dict) -> bool:
        cid = _extract_condition_id(m)
        outs = _extract_outcomes(m)
        return bool(cid) and len(outs) >= 2 and _is_game_moneyline_market(m)

    for m in mkts:
        smt = str(m.get("sportsMarketType") or "").upper()
        if smt in preferred and _usable_market(m):
            return m
    for m in mkts:
        smt = str(m.get("sportsMarketType") or "").upper()
        if smt and ("MONEY" in smt or "WINNER" in smt) and _usable_market(m):
            return m

    bad_pat = re.compile(
        r"Spread|O/U|Total|Assists|Rebounds|Points|1H|1Q|2Q|3Q|4Q|alt|prop|Props",
        re.IGNORECASE,
    )
    for m in mkts:
        outs = _extract_outcomes(m)
        q = str(m.get("question") or "")
        if not isinstance(outs, list) or len(outs) != 2:
            continue
        if any(str(o).strip().upper() in {"OVER", "UNDER", "YES", "NO"} for o in outs):
            continue
        if not _is_game_moneyline_market(m):
            continue
        if bad_pat.search(q):
            continue
        if _usable_market(m):
            return m
    return None


def _has_nba_text(val: Any) -> bool:
    if not val:
        return False
    s = str(val).lower()
    if "nba" in s:
        return True
    if "national basketball association" in s:
        return True
    return False


def _series_list_has_nba(val: Any) -> bool:
    if not isinstance(val, list):
        return False
    for item in val:
        if not isinstance(item, dict):
            continue
        sid = item.get("id")
        if sid is not None:
            try:
                if int(sid) == NBA_SERIES_ID:
                    return True
            except Exception:
                pass
        for key in ("title", "slug", "ticker", "name"):
            if _has_nba_text(item.get(key)):
                return True
    return False


def _extract_tag_names(ev: dict) -> List[str]:
    tags = ev.get("tags") or []
    names: List[str] = []
    if isinstance(tags, list):
        for t in tags:
            if isinstance(t, dict):
                tname = t.get("name") or t.get("label") or t.get("title")
            else:
                tname = None
            if tname:
                names.append(str(tname))
    return names


def _tags_contain_required(ev: dict) -> bool:
    names = _extract_tag_names(ev)
    if not names:
        return False
    lower = {n.strip().lower() for n in names}
    return NBA_REQUIRED_TAG_NAMES.issubset(lower)


def _is_nba_event(ev: dict) -> bool:
    series_id = ev.get("seriesId") or ev.get("series_id")
    if series_id is not None:
        try:
            if int(series_id) == NBA_SERIES_ID:
                return _tags_contain_required(ev)
        except Exception:
            pass

    # series list check (some events store series as list)
    for key in ("series", "league", "sport"):
        if _series_list_has_nba(ev.get(key)):
            return _tags_contain_required(ev)

    # tag name check (tag IDs are not reliable)
    if _tags_contain_required(ev):
        return True

    # fallback: check other fields for "NBA"
    for key in ("league", "sport", "series", "title", "slug", "question"):
        if _has_nba_text(ev.get(key)):
            return _tags_contain_required(ev)

    return False


def _pick_address_from_value(v: Any) -> Optional[str]:
    if isinstance(v, str) and v.startswith("0x") and len(v) >= 42:
        return v
    if isinstance(v, dict):
        for k in ("address", "contractAddress", "contract", "id"):
            vv = v.get(k)
            if isinstance(vv, str) and vv.startswith("0x"):
                return vv
    return None


def _scan_for_address(ev: dict, keys: List[str]) -> Optional[str]:
    for key in keys:
        if key in ev:
            v = _pick_address_from_value(ev.get(key))
            if v:
                return v

    mkts = ev.get("markets")
    if isinstance(mkts, list):
        for m in mkts:
            if not isinstance(m, dict):
                continue
            for key in keys:
                if key in m:
                    v = _pick_address_from_value(m.get(key))
                    if v:
                        return v
    return None


def _extract_ctf_exchange_address(ev: dict) -> Optional[str]:
    keys = [
        "ctfExchange",
        "ctfExchangeAddress",
        "ctf_exchange",
        "ctf_exchange_address",
        "exchangeAddress",
        "exchange_address",
        "exchange",
        "clobExchangeAddress",
        "clobExchange",
    ]
    return _scan_for_address(ev, keys)


def _extract_conditional_tokens_address(ev: dict) -> Optional[str]:
    keys = [
        "conditionalTokens",
        "conditionalTokensAddress",
        "conditional_tokens",
        "conditionalTokensContract",
        "conditionalTokensContractAddress",
        "conditional_tokens_address",
    ]
    return _scan_for_address(ev, keys)


# -----------------------------
# Public API
# -----------------------------
def get_nba_event_id_addresses(
    limit: int = 200,
    max_pages: Optional[int] = None,
    verbose: bool = True,
    show_progress: bool = True,
    fallback_to_defaults: bool = True,
    moneyline_only: bool = True,
    checkpoint_path: Optional[str] = None,
    checkpoint_every: int = 5000,
    resume: bool = True,
    output_path: Optional[str] = None,
    flush_every: int = 1000,
    keep_in_memory: bool = True,
) -> List[Dict[str, Any]]:
    """
    Returns a list of dicts with event_id, market_id, and addresses
    for NBA moneyline events.

    Checkpointing:
      - Set checkpoint_path to enable periodic saves.
      - checkpoint_every is approximate (saved at page boundaries).
      - resume=True will pick up from the last checkpoint.

    Incremental parquet:
      - Set output_path to a directory, or a .parquet path (creates <name>_parts/).
      - flush_every controls how many kept rows per part.
      - keep_in_memory=False avoids storing full results in RAM.
    """
    session = _build_session()

    base_params = {
        "closed": "true",
        "order": "endDate",
        "ascending": "false",
    }
    param_sets = [
        {**base_params, "seriesId": NBA_SERIES_ID, "tagId": NBA_GAME_TAG_ID},
        {**base_params, "series_id": NBA_SERIES_ID, "tag_id": NBA_GAME_TAG_ID},
        {**base_params, "seriesId": NBA_SERIES_ID},
        {**base_params, "tagId": NBA_GAME_TAG_ID},
    ]

    results: List[Dict[str, Any]] = []
    seen: set[int] = set()
    scanned_count = 0
    kept_count = 0
    last_checkpoint_scanned = 0

    start_param_idx = 0
    pagination_state: Optional[Dict[str, Any]] = None
    last_param_index = start_param_idx
    output_dir = _resolve_output_dir(output_path)
    part_index = 0
    pending_rows: List[Dict[str, Any]] = []

    defaults = _load_default_addresses()

    if resume and checkpoint_path:
        ckpt = _load_checkpoint(checkpoint_path)
        if ckpt:
            if keep_in_memory:
                results = ckpt.get("results", []) or []
            seen = set(ckpt.get("seen_event_ids", []) or [])
            scanned_count = int(ckpt.get("scanned_count", 0) or 0)
            kept_count = int(ckpt.get("kept_count", len(results)) or len(results))
            last_checkpoint_scanned = scanned_count
            start_param_idx = int(ckpt.get("param_index", 0) or 0)
            pagination_state = ckpt.get("pagination_state") or None
            last_param_index = start_param_idx
            if output_dir is None:
                output_dir = ckpt.get("output_dir") or None
            part_index = int(ckpt.get("part_index", 0) or 0)

    kept_pbar = None
    if show_progress and tqdm is not None:
        kept_pbar = tqdm(
            total=None,
            desc="NBA moneyline kept",
            unit="event",
            position=1,
            leave=True,
            initial=kept_count,
        )

    def flush_pending(force: bool = False) -> None:
        nonlocal part_index
        nonlocal pending_rows
        if output_dir is None:
            pending_rows = []
            return
        if not pending_rows:
            return
        if not force and len(pending_rows) < flush_every:
            return
        part_index = _write_parquet_part(output_dir, part_index, pending_rows)
        pending_rows = []

    def maybe_checkpoint(param_index: int, state: Dict[str, Any]) -> None:
        nonlocal last_checkpoint_scanned
        nonlocal pagination_state
        nonlocal last_param_index
        pagination_state = dict(state)
        last_param_index = param_index
        flush_pending(force=True)
        if not checkpoint_path:
            return
        if scanned_count - last_checkpoint_scanned < checkpoint_every:
            return
        payload = {
            "param_index": param_index,
            "pagination_state": pagination_state,
            "scanned_count": scanned_count,
            "kept_count": kept_count,
            "seen_event_ids": sorted(seen),
            "results": results if keep_in_memory else [],
            "output_dir": output_dir,
            "part_index": part_index,
            "updated_at": int(time.time()),
        }
        _save_checkpoint(checkpoint_path, payload)
        last_checkpoint_scanned = scanned_count

    try:
        for param_index in range(start_param_idx, len(param_sets)):
            found_any = False
            state = pagination_state if param_index == start_param_idx else None
            if state is None:
                state = {"scanned_count": scanned_count}
            else:
                state["scanned_count"] = scanned_count

            def _on_page_done(s: Dict[str, Any], _batch_len: int) -> None:
                maybe_checkpoint(param_index, s)

            for ev in _iter_events_with_params(
                session,
                param_sets[param_index],
                limit=limit,
                max_pages=max_pages,
                verbose=verbose,
                show_progress=show_progress,
                state=state,
                on_page_done=_on_page_done,
            ):
                found_any = True
                scanned_count += 1
                state["scanned_count"] = scanned_count

                if not _is_nba_event(ev):
                    continue

                moneyline_market = _pick_moneyline_market(ev)
                if moneyline_only and moneyline_market is None:
                    continue

                event_id = _extract_event_id(ev)
                if event_id is None or event_id in seen:
                    continue
                seen.add(event_id)

                market_id = None
                if moneyline_market is not None:
                    market_id = moneyline_market.get("id")

                ctf = _extract_ctf_exchange_address(ev)
                ctf = ctf or (defaults["ctf_exchange_address"] if fallback_to_defaults else None)

                ct = _extract_conditional_tokens_address(ev)
                ct = ct or (defaults["conditional_tokens_address"] if fallback_to_defaults else None)

                row = {
                    "event_id": event_id,
                    "market_id": market_id,
                    "ctf_exchange_address": ctf,
                    "conditional_tokens_address": ct,
                }
                if keep_in_memory:
                    results.append(row)
                if output_dir is not None:
                    pending_rows.append(row)
                    flush_pending(force=False)
                kept_count += 1
                if kept_pbar is not None:
                    kept_pbar.update(1)

            if found_any:
                break
    finally:
        flush_pending(force=True)
        if kept_pbar is not None:
            kept_pbar.close()

        if checkpoint_path:
            payload = {
                "param_index": min(last_param_index, len(param_sets) - 1),
                "pagination_state": pagination_state,
                "scanned_count": scanned_count,
                "kept_count": kept_count,
                "seen_event_ids": sorted(seen),
                "results": results if keep_in_memory else [],
                "output_dir": output_dir,
                "part_index": part_index,
                "updated_at": int(time.time()),
            }
            _save_checkpoint(checkpoint_path, payload)

    return results


if __name__ == "__main__":
    rows = get_nba_event_id_addresses()
    print(f"Found {len(rows)} NBA moneyline events")
    for row in rows[:10]:
        print(row)
