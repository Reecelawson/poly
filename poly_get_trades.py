import json
import os
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

import requests

import numpy as np
import pandas as pd
from web3 import Web3

import poly_nba_wallet_pnl_v2 as pnl
from poly_nba_wallet_pnl_v2 import (
    fetch_all_market_trades,
    filter_exchange_side_fills,
    expand_wallet_side,
    get_settlement_for_event,
)

NBA_ADDRESSES_PATH = os.path.join(os.path.dirname(__file__), "data", "nba", "addresses.json")

def _load_addresses_from_json(path: str = NBA_ADDRESSES_PATH) -> dict:
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {}


def _is_contract(w3: Web3, address: str) -> bool:
    code = w3.eth.get_code(Web3.to_checksum_address(address))
    return code is not None and code != b"" and code != b"\x00"


def _has_nba_text(val: object) -> bool:
    if not val:
        return False
    s = str(val).lower()
    if "nba" in s:
        return True
    if "national basketball association" in s:
        return True
    return False


def _series_list_has_nba(val: object) -> bool:
    if not isinstance(val, list):
        return False
    for item in val:
        if not isinstance(item, dict):
            continue
        sid = item.get("id")
        if sid is not None:
            try:
                if int(sid) == pnl.NBA_SERIES_ID:
                    return True
            except Exception:
                pass
        for key in ("title", "slug", "ticker", "name"):
            if _has_nba_text(item.get(key)):
                return True
    return False


def _is_nba_event(ev: dict) -> bool:
    series_id = ev.get("seriesId") or ev.get("series_id")
    if series_id is not None:
        try:
            if int(series_id) == pnl.NBA_SERIES_ID:
                return True
        except Exception:
            pass

    for key in ("series", "league", "sport"):
        if _series_list_has_nba(ev.get(key)):
            return True

    tags = ev.get("tags")
    if isinstance(tags, list):
        for t in tags:
            if isinstance(t, dict):
                tname = t.get("name") or t.get("label") or t.get("title")
            else:
                tname = None
            if _has_nba_text(tname):
                return True

    for key in ("league", "sport", "series", "title", "slug", "question"):
        if _has_nba_text(ev.get(key)):
            return True

    return False


def _print_event_summary(ev: dict, event_id: int | None = None) -> None:
    title = ev.get("title") or ev.get("question") or ""
    series_id = ev.get("seriesId") or ev.get("series_id")
    sport = ev.get("sport") or ev.get("sports") or ev.get("league")
    league = ev.get("league") or ev.get("competition") or ev.get("series")

    tags = ev.get("tags") or []
    tag_ids = []
    tag_names = []
    if isinstance(tags, list):
        for t in tags:
            if isinstance(t, dict):
                tid = t.get("id") or t.get("tagId") or t.get("tag_id")
                tname = t.get("name") or t.get("label") or t.get("title")
            else:
                tid = t
                tname = None
            if tid is not None:
                tag_ids.append(tid)
            if tname:
                tag_names.append(tname)

    mkts = ev.get("markets") or []
    market_types = []
    for m in mkts:
        if not isinstance(m, dict):
            continue
        smt = m.get("sportsMarketType")
        if smt:
            market_types.append(smt)
    market_types = sorted(set(market_types))

    ml = pnl._pick_moneyline_market(ev)
    ml_q = None
    if ml is not None:
        ml_q = ml.get("question") or ml.get("title") or ml.get("name")

    if event_id is None:
        event_id = ev.get("id")
    print(f"event_id: {event_id}")
    print(f"title: {title}")
    print(f"series_id: {series_id}")
    print(f"sport/league: {sport or ''} {league or ''}".strip())
    print(f"tags (ids): {tag_ids}")
    if tag_names:
        print(f"tags (names): {tag_names}")
    print(f"num_markets: {len(mkts)}")
    print(f"market_types: {market_types}")
    print(f"moneyline_market: {ml_q}")


def _fetch_event_by_slug(session: requests.Session, slug: str) -> dict:
    params_list = [
        {"slug": slug},
        {"slug": [slug]},
        {"slugs": [slug]},
    ]
    for params in params_list:
        data = session.get(f"{pnl.GAMMA_BASE}/events", params=params, timeout=30).json()
        if isinstance(data, list) and data:
            return data[0]
        if isinstance(data, dict):
            for key in ("data", "events", "results"):
                v = data.get(key)
                if isinstance(v, list) and v:
                    return v[0]
    raise ValueError(f"No event found for slug={slug}")


def _slug_from_value(value: str) -> str:
    v = value.strip().rstrip("/")
    if v.startswith("http://") or v.startswith("https://"):
        path = urlparse(v).path.strip("/")
        parts = path.split("/")
        if "event" in parts:
            idx = parts.index("event")
            if idx + 1 < len(parts):
                return parts[idx + 1]
        return parts[-1]
    if "/" in v:
        return v.split("/")[-1]
    return v


def _assert_nba_moneyline(event_id: int) -> None:
    with requests.Session() as s:
        ev = pnl.fetch_event_by_id(s, event_id)
    is_nba = _is_nba_event(ev)
    ml = pnl._pick_moneyline_market(ev)

    if is_nba and ml is not None:
        q = ml.get("question") or ml.get("title") or ""
        print(f"NBA moneyline confirmed for event_id={event_id}: {q}")
        return

    if not is_nba and ml is None:
        raise ValueError(f"event_id={event_id} is not NBA and no moneyline market found.")
    if not is_nba:
        raise ValueError(f"event_id={event_id} is not NBA but has a moneyline market.")
    raise ValueError(f"event_id={event_id} is NBA but no moneyline market found.")


def describe_event(event_id: int) -> None:
    """
    Print a quick summary of an event: sport/league/series, tags, and market types.
    """
    with requests.Session() as s:
        ev = pnl.fetch_event_by_id(s, event_id)
    _print_event_summary(ev, event_id=event_id)


def describe_event_from_slug_or_url(value: str) -> None:
    """
    Print event summary from a Polymarket URL or slug.
    """
    slug = _slug_from_value(value)
    with requests.Session() as s:
        ev = _fetch_event_by_slug(s, slug)
    _print_event_summary(ev, event_id=ev.get("id"))


def resolve_addresses(rpc_url: str | None = None) -> tuple[str, str]:
    """
    Resolve addresses from JSON config, then optionally verify via RPC.
    Returns (ctf_exchange_address, conditional_tokens_address).

    Note: RPC cannot 'discover' these per-event; it can only verify a given address.
    """
    data = _load_addresses_from_json()
    ctf = data.get("ctf_exchange_address") or pnl.CTF_EXCHANGE_ADDRESS
    ct = data.get("conditional_tokens_address") or pnl.CONDITIONAL_TOKENS_ADDRESS

    if rpc_url:
        w3 = Web3(Web3.HTTPProvider(rpc_url))
        if not _is_contract(w3, ctf):
            raise ValueError(f"CTF exchange address has no code: {ctf}")
        if not _is_contract(w3, ct):
            raise ValueError(f"ConditionalTokens address has no code: {ct}")

    return ctf, ct


def configure_addresses(rpc_url: str | None = None) -> tuple[str, str]:
    """
    Loads addresses and applies them to the underlying pnl module.
    """
    ctf, ct = resolve_addresses(rpc_url=rpc_url)
    pnl.CTF_EXCHANGE_ADDRESS = ctf
    pnl.CONDITIONAL_TOKENS_ADDRESS = ct
    return ctf, ct


def get_all_market_trades(event_id):
    # Ensure module-level addresses are set before fetching trades/settlement.
    configure_addresses(rpc_url=pnl.DRPC_URL)
    _assert_nba_moneyline(event_id)
    df = fetch_all_market_trades(
        event_id=event_id,
        max_workers=20,
        chunk_size=500,
        include_settlement_trades=True,
        use_chain_settlement=True,
        use_event_time_window=True,
        start_buffer_hours=1,   # start before listing
        end_buffer_hours=12,    # capture post‑close trades + auto‑settlement
    )

    df_safe = df.copy()

    # columns that can overflow int64 in Arrow
    big_int_cols = [c for c in df_safe.columns if c.endswith("_asset_id") or c.endswith("_amount_raw")]

    for c in big_int_cols:
        df_safe[c] = df_safe[c].astype(str)

    df_safe.to_parquet(f"nba_moneyline_{event_id}.parquet", index=False)
    print('trades saved for event: ', event_id)

def add_settlement(parquet_path):
    df = pd.read_parquet(parquet_path)
    df_ui = filter_exchange_side_fills(df, exchange_address=exchange_address)
    w = expand_wallet_side(df_ui)
    settlement = get_settlement_for_event(event_id)

    w = w.copy()
    w["notional"] = w["size"] * w["price"]
    w["cash_flow"] = np.where(w["wallet_side"] == "BUY", -w["notional"], w["notional"])
    w["pos_change"] = np.where(w["wallet_side"] == "BUY", w["size"], -w["size"])

    # Settlement payout (0/1 or fractional) per outcome.
    w["settle"] = w["outcome"].map(settlement).fillna(0.0)

    # Fee allocation: taker pays.
    w["fee_alloc"] = np.where(w["wallet_role"] == "taker", w["fee"], 0.0)

    # Per-row PnL contribution.
    w["pnl_contrib"] = w["cash_flow"] + (w["pos_change"] * w["settle"]) - w["fee_alloc"]
    return w
