# poly_nba_wallet_pnl.py
# Purpose:
# - Discover closed NBA game events (Gamma)
# - Pick the moneyline market per event
# - Fetch trades for that market (Data API)
# - Compute per-wallet: num_trades, volume (gross matched), profit (cashflow + settlement)
# - Resolve winner + settlement timestamp via Polymarket Subgraph (The Graph)
# - CACHE settlement lookups locally in a Parquet file to minimize The Graph calls
#
# Requirements:
#   pip install pandas requests pyarrow
# Env:
#   export THEGRAPH_API_KEY="..."   # Graph gateway key

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

# -----------------------------
# Endpoints / constants
# -----------------------------
GAMMA_BASE = "https://gamma-api.polymarket.com"
DATA_BASE = "https://data-api.polymarket.com"

# NBA discovery params
NBA_SERIES_ID = 10345
NBA_GAME_TAG_ID = 100639

# Polymarket subgraph deployment id (The Graph gateway)
# (This is widely used in examples; if it ever changes, update here.)
POLYMARKET_SUBGRAPH_ID = "81Dm16JjuFSrqz813HysXoUPvzTwE7fsfPk2RTf66nyC"

DEFAULT_TIMEOUT_S = 30
MAX_RETRIES = 6


# -----------------------------
# HTTP helpers
# -----------------------------
def _sleep_backoff(attempt: int) -> None:
    time.sleep(min(2**attempt, 30))


def _get_json(
    session: requests.Session,
    url: str,
    params: Optional[Dict[str, Any]] = None,
    timeout_s: int = DEFAULT_TIMEOUT_S,
) -> Any:
    params = params or {}
    last_err: Optional[Exception] = None
    for attempt in range(MAX_RETRIES):
        try:
            r = session.get(url, params=params, timeout=timeout_s)
            if r.status_code == 429:
                _sleep_backoff(attempt)
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last_err = e
            _sleep_backoff(attempt)
    raise RuntimeError(f"Failed GET {url} params={params}") from last_err


def _post_json(
    session: requests.Session,
    url: str,
    payload: Dict[str, Any],
    timeout_s: int = DEFAULT_TIMEOUT_S,
) -> Any:
    last_err: Optional[Exception] = None
    for attempt in range(MAX_RETRIES):
        try:
            r = session.post(url, json=payload, timeout=timeout_s)
            if r.status_code == 429:
                _sleep_backoff(attempt)
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last_err = e
            _sleep_backoff(attempt)
    raise RuntimeError(f"Failed POST {url}") from last_err


# -----------------------------
# Local Parquet cache (conditionId -> settlement)
# -----------------------------
CACHE_COLUMNS = [
    "moneyline_condition_id",  # primary key
    "winner_outcome",
    "winner_index",
    "settlement_utc",
    "payout_numerators_json",
    "payout_denominator",
    "resolved",
    "last_checked_utc",
]


def load_settlement_cache(cache_path: str) -> pd.DataFrame:
    """Load cache if exists; otherwise return empty cache dataframe."""
    if cache_path and os.path.exists(cache_path):
        df = pd.read_parquet(cache_path)
        # normalize dtypes
        if "settlement_utc" in df.columns:
            df["settlement_utc"] = pd.to_datetime(df["settlement_utc"], utc=True, errors="coerce")
        if "last_checked_utc" in df.columns:
            df["last_checked_utc"] = pd.to_datetime(df["last_checked_utc"], utc=True, errors="coerce")
        if "resolved" in df.columns:
            df["resolved"] = df["resolved"].fillna(False).astype(bool)
        # ensure required columns exist
        for c in CACHE_COLUMNS:
            if c not in df.columns:
                df[c] = pd.NA
        return df[CACHE_COLUMNS].copy()

    return pd.DataFrame({c: pd.Series(dtype="object") for c in CACHE_COLUMNS})


def save_settlement_cache(cache_df: pd.DataFrame, cache_path: str) -> None:
    """Write cache to parquet (atomic-ish via temp rename)."""
    if not cache_path:
        return
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    tmp = cache_path + ".tmp"
    cache_df.to_parquet(tmp, index=False)
    os.replace(tmp, cache_path)


def _cache_get(cache_df: pd.DataFrame, condition_id: str) -> Optional[pd.Series]:
    if cache_df is None or cache_df.empty:
        return None
    m = cache_df["moneyline_condition_id"] == condition_id
    if not m.any():
        return None
    return cache_df.loc[m].iloc[0]


def _cache_upsert(cache_df: pd.DataFrame, row: Dict[str, Any]) -> pd.DataFrame:
    """
    Upsert one cache row by moneyline_condition_id.
    Prefer resolved rows; otherwise prefer most recent last_checked_utc.
    """
    row_df = pd.DataFrame([row])
    # normalize datetime
    if "settlement_utc" in row_df.columns:
        row_df["settlement_utc"] = pd.to_datetime(row_df["settlement_utc"], utc=True, errors="coerce")
    if "last_checked_utc" in row_df.columns:
        row_df["last_checked_utc"] = pd.to_datetime(row_df["last_checked_utc"], utc=True, errors="coerce")

    if cache_df is None or cache_df.empty:
        out = row_df.copy()
    else:
        out = pd.concat([cache_df, row_df], ignore_index=True)

    out["resolved"] = out["resolved"].fillna(False).astype(bool)
    out["_resolved_sort"] = out["resolved"].astype(int)
    out["last_checked_utc"] = pd.to_datetime(out["last_checked_utc"], utc=True, errors="coerce")

    out = (
        out.sort_values(
            by=["moneyline_condition_id", "_resolved_sort", "last_checked_utc"],
            ascending=[True, False, False],
            na_position="last",
        )
        .drop(columns=["_resolved_sort"], errors="ignore")
        .drop_duplicates(subset=["moneyline_condition_id"], keep="first")
        .reset_index(drop=True)
    )

    for c in CACHE_COLUMNS:
        if c not in out.columns:
            out[c] = pd.NA
    return out[CACHE_COLUMNS].copy()


# -----------------------------
# Gamma: events/markets
# -----------------------------
def fetch_closed_nba_game_events(
    session: requests.Session,
    limit: int = 200,
    max_pages: int = 2000,
    verbose: bool = False,
) -> List[dict]:
    """Closed NBA game events via Gamma API offset/limit paging."""
    out: List[dict] = []
    offset = 0

    for page_idx in range(max_pages):
        params = {
            "series_id": NBA_SERIES_ID,
            "tag_id": NBA_GAME_TAG_ID,
            "closed": "true",
            "limit": limit,
            "offset": offset,
            "order": "endDate",
            "ascending": "false",
        }
        batch = _get_json(session, f"{GAMMA_BASE}/events", params=params)
        if not isinstance(batch, list) or not batch:
            break

        out.extend(batch)
        offset += len(batch)   # not limit

        if verbose and page_idx % 10 == 0:
            print(f"[events] fetched={len(out)} last_batch={len(batch)}")

        if len(batch) < limit:
            break

    return out


def fetch_event_by_id(session: requests.Session, event_id: int) -> dict:
    data = _get_json(session, f"{GAMMA_BASE}/events", params={"id": [event_id]})
    if not data:
        raise ValueError(f"No event returned for id={event_id}")
    return data[0]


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


def _pick_moneyline_market(ev: dict) -> dict:
    """
    Pick the moneyline / match-winner market dict from an event.

    Priority:
    1) sportsMarketType in {MONEYLINE, MONEY_LINE, MATCH_WINNER, WINNER} (case-insensitive)
    2) sportsMarketType contains MONEY or WINNER
    3) heuristic: 2 team outcomes; question not spread/total/props
    """
    mkts = ev.get("markets") or []
    if not mkts:
        raise ValueError("Event has no markets")

    preferred = {"MONEYLINE", "MONEY_LINE", "MATCH_WINNER", "WINNER"}

    def _usable_market(m: dict) -> bool:
        cid = _extract_condition_id(m)
        outs = _extract_outcomes(m)
        return bool(cid) and len(outs) >= 2

    for m in mkts:
        smt = str(m.get("sportsMarketType") or "").upper()
        if smt in preferred and _usable_market(m):
            return m
    for m in mkts:
        smt = str(m.get("sportsMarketType") or "").upper()
        if smt and ("MONEY" in smt or "WINNER" in smt) and _usable_market(m):
            return m

    bad_pat = r"Spread|O/U|Total|Assists|Rebounds|Points|1H|1Q|2Q|3Q|4Q|alt|prop|Props"
    for m in mkts:
        outs = _extract_outcomes(m)
        q = str(m.get("question") or "")
        if not isinstance(outs, list) or len(outs) != 2:
            continue
        if any(str(o).strip().upper() in {"OVER", "UNDER", "YES", "NO"} for o in outs):
            continue
        if pd.Series([q]).str.contains(bad_pat, case=False, na=False).iloc[0]:
            continue
        if _usable_market(m):
            return m

    # As a last resort, return any market (even if missing fields) to let caller
    # raise with details.
    return mkts[0]


# -----------------------------
# Data API: trades
# -----------------------------
import requests

def fetch_all_trades_for_condition(
    session: requests.Session,
    condition_id: str,
    limit: int = 1000,        # page size
    taker_only: bool = False,
    max_pages: int = 5000,
) -> List[dict]:
    trades: List[dict] = []
    offset = 0

    # Safety: the docs cap offset at 10000
    limit = int(limit)
    if limit <= 0:
        return trades

    while offset <= 10000 and len(trades) < (max_pages * limit):
        params = {
            "market": condition_id,
            "limit": limit,
            "offset": offset,
            "takerOnly": "true" if taker_only else "false",
        }

        try:
            batch = _get_json(session, f"{DATA_BASE}/trades", params=params)
        except RuntimeError as e:
            # unwrap HTTP status if present
            cause = getattr(e, "__cause__", None)
            if isinstance(cause, requests.HTTPError) and cause.response is not None:
                status = cause.response.status_code
                if status == 400:
                    # Data API often uses 400 to indicate offset is no longer valid for this market
                    break
            raise  # re-raise other errors

        if not isinstance(batch, list) or not batch:
            break

        trades.extend(batch)
        offset += len(batch)

        # last page
        if len(batch) < limit:
            break

    return trades



# -----------------------------
# The Graph: settlement resolver
# -----------------------------
def _thegraph_endpoint(api_key: str, subgraph_id: str = POLYMARKET_SUBGRAPH_ID) -> str:
    return f"https://gateway.thegraph.com/api/{api_key}/subgraphs/id/{subgraph_id}"


def resolve_condition_via_subgraph(
    session: requests.Session,
    condition_id: str,
    outcomes: List[str],
    thegraph_api_key: Optional[str] = None,
    subgraph_id: str = POLYMARKET_SUBGRAPH_ID,
) -> Tuple[Optional[str], Optional[pd.Timestamp], Optional[int], Optional[List[int]], Optional[int]]:
    """
    Returns:
      winner_outcome_label, settlement_utc, winner_index, payout_numerators, payout_denominator

    If unresolved/not indexed, returns (None, None, None, None, None).
    """
    api_key = thegraph_api_key or os.getenv("THEGRAPH_API_KEY") or os.getenv("POLYMARKET_SUBGRAPH_API_KEY")
    if not api_key:
        raise RuntimeError("Missing THEGRAPH_API_KEY (or POLYMARKET_SUBGRAPH_API_KEY)")

    endpoint = _thegraph_endpoint(api_key=api_key, subgraph_id=subgraph_id)

    query = """
    query($id: ID!) {
      condition(id: $id) {
        id
        resolutionTimestamp
        payoutNumerators
        payoutDenominator
      }
    }
    """.strip()

    resp = _post_json(session, endpoint, {"query": query, "variables": {"id": condition_id}})
    if resp.get("errors"):
        raise RuntimeError(f"The Graph error: {resp['errors']}")

    cond = (resp.get("data") or {}).get("condition")
    if not cond:
        return None, None, None, None, None

    rt = cond.get("resolutionTimestamp")
    nums = cond.get("payoutNumerators")
    den = cond.get("payoutDenominator")

    if rt is None or nums is None or den is None:
        return None, None, None, None, None

    try:
        rt_i = int(rt)
        den_i = int(den)
        nums_i = [int(x) for x in nums]
    except Exception:
        return None, None, None, None, None

    if den_i <= 0 or not nums_i:
        return None, None, None, None, None

    # Winner index: numerator == denominator (typical); else argmax
    winners = [i for i, n in enumerate(nums_i) if n == den_i]
    winner_idx = winners[0] if winners else int(max(range(len(nums_i)), key=lambda i: nums_i[i]))
    winner_outcome = outcomes[winner_idx] if 0 <= winner_idx < len(outcomes) else None

    settlement_utc = pd.to_datetime(rt_i, unit="s", utc=True, errors="coerce")
    return winner_outcome, settlement_utc, winner_idx, nums_i, den_i


def resolve_condition_with_cache(
    session: requests.Session,
    condition_id: str,
    outcomes: List[str],
    cache_df: pd.DataFrame,
    cache_path: str,
    thegraph_api_key: Optional[str] = None,
) -> Tuple[Optional[str], Optional[pd.Timestamp], pd.DataFrame]:
    """
    Cache-first resolver:
      - If cache has resolved record: return it (no Graph call)
      - Else: query Graph, upsert cache row, return result

    Returns: winner_outcome, settlement_utc, updated_cache_df
    """
    cached = _cache_get(cache_df, condition_id)
    if cached is not None and bool(cached.get("resolved", False)):
        winner = cached.get("winner_outcome")
        settle = pd.to_datetime(cached.get("settlement_utc"), utc=True, errors="coerce")
        return (winner if pd.notna(winner) else None), (settle if pd.notna(settle) else None), cache_df

    winner, settlement_utc, winner_idx, nums_i, den_i = resolve_condition_via_subgraph(
        session=session,
        condition_id=condition_id,
        outcomes=outcomes,
        thegraph_api_key=thegraph_api_key,
    )

    now = pd.Timestamp.now(tz="UTC")
    resolved = bool(winner is not None and settlement_utc is not None and pd.notna(settlement_utc))

    row = {
        "moneyline_condition_id": condition_id,
        "winner_outcome": winner,
        "winner_index": winner_idx if winner_idx is not None else pd.NA,
        "settlement_utc": settlement_utc,
        "payout_numerators_json": json.dumps(nums_i) if nums_i is not None else pd.NA,
        "payout_denominator": int(den_i) if den_i is not None else pd.NA,
        "resolved": resolved,
        "last_checked_utc": now,
    }

    cache_df = _cache_upsert(cache_df, row)
    save_settlement_cache(cache_df, cache_path)
    return winner, settlement_utc, cache_df


# -----------------------------
# PnL: wallet profit + volume
# -----------------------------
def compute_wallet_profit_volume(trades: List[dict], winner_outcome: Optional[str]) -> pd.DataFrame:
    """
    Wallet-level metrics:
      proxyWallet, num_trades, volume, profit, net_cashflow, final_value

    volume = sum(size*price) across BUY + SELL (gross matched volume)
    profit = net_cashflow + settlement value of ending inventory (requires winner_outcome)
    """
    cols = ["proxyWallet", "num_trades", "volume", "profit", "net_cashflow", "final_value"]
    if not trades:
        return pd.DataFrame(columns=cols)

    df = pd.DataFrame(trades).copy()

    required = {"proxyWallet", "side", "size", "price", "transactionHash", "outcome"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Trades missing fields: {sorted(missing)}")

    df["size"] = pd.to_numeric(df["size"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["proxyWallet", "side", "size", "price", "outcome", "transactionHash"]).copy()
    if df.empty:
        return pd.DataFrame(columns=cols)

    # notional & cashflow
    df["notional"] = df["size"] * df["price"]
    df["cashflow"] = df["notional"] * df["side"].map({"BUY": -1.0, "SELL": 1.0})
    df["shares_delta"] = df["size"] * df["side"].map({"BUY": 1.0, "SELL": -1.0})

    # wallet+outcome: settle inventory
    g = df.groupby(["proxyWallet", "outcome"], dropna=False).agg(
        num_trades=("transactionHash", "count"),
        net_cashflow=("cashflow", "sum"),
        shares=("shares_delta", "sum"),
        volume=("notional", "sum"),
    ).reset_index()

    if winner_outcome is None:
        g["final_value"] = float("nan")
    else:
        g["final_value"] = g["shares"] * (g["outcome"] == winner_outcome).astype(float)

    w = g.groupby("proxyWallet", as_index=False).agg(
        num_trades=("num_trades", "sum"),
        volume=("volume", "sum"),
        net_cashflow=("net_cashflow", "sum"),
        final_value=("final_value", "sum"),
    )
    w["profit"] = w["net_cashflow"] + w["final_value"]
    return w[cols]


# -----------------------------
# Event pipeline: one event -> wallet rows
# -----------------------------
def build_event_wallet_profit_volume(
    session: requests.Session,
    event_id: int,
    cache_df: pd.DataFrame,
    cache_path: str,
    thegraph_api_key: Optional[str] = None,
    trades_limit: int = 10000,
    taker_only: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (df_event_wallets, updated_cache_df).

    Output columns:
      event_id, event_title, event_slug,
      event_end_utc, event_end_date_utc,
      settlement_utc, settlement_date_utc,
      moneyline_market_id, moneyline_condition_id, winner_outcome,
      proxyWallet, num_trades, volume, profit
      net_cashflow, final_value
    """
    ev = fetch_event_by_id(session, event_id)
    ml = _pick_moneyline_market(ev)

    condition_id = _extract_condition_id(ml)
    market_id = ml.get("id")
    outcomes = _extract_outcomes(ml)

    if not condition_id or not isinstance(outcomes, list) or len(outcomes) < 2:
        smt = str(ml.get("sportsMarketType") or "")
        q = str(ml.get("question") or ml.get("title") or "")
        keys = sorted([k for k in ml.keys()])
        raise ValueError(
            "Moneyline market missing conditionId/outcomes "
            f"(event_id={event_id}, market_id={market_id}, sportsMarketType={smt}, "
            f"question={q!r}, keys={keys})"
        )

    # Resolve settlement via cache/subgraph
    winner_outcome, settlement_utc, cache_df = resolve_condition_with_cache(
        session=session,
        condition_id=condition_id,
        outcomes=outcomes,
        cache_df=cache_df,
        cache_path=cache_path,
        thegraph_api_key=thegraph_api_key,
    )

    # Trades
    trades = fetch_all_trades_for_condition(
        session=session,
        condition_id=condition_id,
        limit=trades_limit,
        taker_only=taker_only,
    )

    w = compute_wallet_profit_volume(trades, winner_outcome=winner_outcome)

    # Event metadata
    event_end_utc = pd.to_datetime(ev.get("endDate"), utc=True, errors="coerce")
    settlement_date_utc = settlement_utc.date() if settlement_utc is not None and pd.notna(settlement_utc) else None

    if w.empty:
        w = pd.DataFrame(columns=["proxyWallet", "num_trades", "volume", "profit", "net_cashflow", "final_value"])

    w["event_id"] = int(event_id)
    w["event_title"] = ev.get("title")
    w["event_slug"] = ev.get("slug")
    w["event_end_utc"] = event_end_utc
    w["event_end_date_utc"] = event_end_utc.date() if pd.notna(event_end_utc) else None

    w["settlement_utc"] = settlement_utc
    w["settlement_date_utc"] = settlement_date_utc

    w["moneyline_market_id"] = market_id
    w["moneyline_condition_id"] = condition_id
    w["winner_outcome"] = winner_outcome

    cols = [
        "event_id",
        "event_end_date_utc",
        "event_end_utc",
        "settlement_date_utc",
        "settlement_utc",
        "event_title",
        "event_slug",
        "moneyline_market_id",
        "moneyline_condition_id",
        "winner_outcome",
        "proxyWallet",
        "num_trades",
        "volume",
        "profit",
        "net_cashflow",
        "final_value",
    ]
    cols = [c for c in cols if c in w.columns]
    w = w[cols].sort_values(["profit", "volume"], ascending=[False, False], na_position="last").reset_index(drop=True)
    return w, cache_df


# -----------------------------
# History: multiple events
# -----------------------------
def build_nba_moneyline_wallet_history(
    cache_path: str = "polymarket_settlement_cache.parquet",
    thegraph_api_key: Optional[str] = None,
    max_events: int = 25,
    events_page_limit: int = 200,
    trades_limit: int = 10000,
    taker_only: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Build wallet x event rows for most recent closed NBA events.
    Uses local parquet cache to minimize The Graph calls.

    Notes:
    - For unresolved markets, winner_outcome/settlement_utc will be None and profit will be NaN.
    - Re-running later will fill in once resolved (cache updates).
    """
    with requests.Session() as s:
        cache_df = load_settlement_cache(cache_path)

        events = fetch_closed_nba_game_events(
            session=s,
            limit=events_page_limit,
            verbose=verbose,
        )

        # sort by endDate desc then take max_events
        ev_rows = []
        for ev in events:
            eid = ev.get("id")
            if eid is None:
                continue
            ev_rows.append({"event_id": int(eid), "endDate": ev.get("endDate")})
        dfe = pd.DataFrame(ev_rows)
        if dfe.empty:
            return pd.DataFrame()

        dfe["endDate"] = pd.to_datetime(dfe["endDate"], utc=True, errors="coerce")
        dfe = dfe.sort_values("endDate", ascending=False).head(int(max_events))

        frames: List[pd.DataFrame] = []
        for i, eid in enumerate(dfe["event_id"].tolist(), start=1):
            if verbose:
                print(f"[{i}/{len(dfe)}] event_id={eid}")
            try:
                df_evt, cache_df = build_event_wallet_profit_volume(
                    session=s,
                    event_id=int(eid),
                    cache_df=cache_df,
                    cache_path=cache_path,
                    thegraph_api_key=thegraph_api_key,
                    trades_limit=trades_limit,
                    taker_only=taker_only,
                )
                frames.append(df_evt)
            except Exception as e:
                if verbose:
                    print(f"  -> skipped (error): {e}")

        # persist cache at end as well (covers cases where you disable per-upsert saving)
        save_settlement_cache(cache_df, cache_path)

        if not frames:
            return pd.DataFrame()

        return pd.concat(frames, ignore_index=True)
