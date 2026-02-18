from __future__ import annotations

import json
import os
import time
import re
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests
try:
    from tqdm import tqdm
except Exception:
    tqdm = None

# -----------------------------
# Endpoints / constants
# -----------------------------
GAMMA_BASE = "https://gamma-api.polymarket.com"
DATA_BASE = "https://data-api.polymarket.com"

# NBA discovery params
NBA_SERIES_ID = 10345
NBA_GAME_TAG_ID = 100639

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


def _extract_token_ids(m: dict) -> List[str]:
    """
    Try to extract outcome token IDs from a Gamma market dict.
    """
    # common fields
    for key in ("tokenIds", "token_ids", "clobTokenIds", "outcomeTokenIds"):
        v = m.get(key)
        if isinstance(v, list) and v:
            return [str(x) for x in v if x is not None]
        if isinstance(v, str) and v.strip().startswith("["):
            try:
                parsed = json.loads(v)
                if isinstance(parsed, list) and parsed:
                    return [str(x) for x in parsed if x is not None]
            except Exception:
                pass

    toks = m.get("tokens")
    if isinstance(toks, list) and toks:
        out: List[str] = []
        for t in toks:
            if not isinstance(t, dict):
                continue
            for k in ("tokenId", "token_id", "id"):
                v = t.get(k)
                if v is not None:
                    out.append(str(v))
                    break
        if out:
            return out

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
        return bool(cid) and len(outs) >= 2 and _is_game_moneyline_market(m)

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
        if not _is_game_moneyline_market(m):
            continue
        if pd.Series([q]).str.contains(bad_pat, case=False, na=False).iloc[0]:
            continue
        if _usable_market(m):
            return m

    # As a last resort, return any market (even if missing fields) to let caller
    # raise with details.
    return mkts[0]

import requests
import pandas as pd
from web3 import Web3
from eth_abi import decode
from datetime import datetime
from typing import List, Dict, Tuple
import time

# -----------------------------
# Configuration
# -----------------------------
DRPC_URL = "https://lb.drpc.live/polygon/AsT7Vxn4r07_jFcWW3IrraC7BnSgCA8R8bCocs5opQTS"
CTF_EXCHANGE_ADDRESS = "0x4bFb41d5B3570DeFd03C39a9A4D8dE6Bd8B8982E"

# OrderFilled event signature
# OrderFilled(bytes32 indexed orderHash, address indexed maker, address indexed taker, 
#             uint256 makerAssetId, uint256 takerAssetId, uint256 makerAmountFilled, 
#             uint256 takerAmountFilled, uint256 fee)
ORDER_FILLED_SIGNATURE = "0x8c5be1e5ebec7d5bd14f71427d1e84f3dd0314c0f7b2291e5b200ac8c7c3b925"

# You can find the actual signature by:
# Web3.keccak(text="OrderFilled(bytes32,address,address,uint256,uint256,uint256,uint256,uint256)").hex()
# But I'll use a common event we know exists - let me use the correct one:
ORDER_FILLED_SIGNATURE = Web3.keccak(text="OrderFilled(bytes32,address,address,uint256,uint256,uint256,uint256,uint256)").hex()

# -----------------------------
# Step 3: Get market start/end blocks
# -----------------------------
def get_block_from_timestamp(w3: Web3, timestamp: int, latest_block: int) -> int:
    """
    Binary search to find block number from timestamp.
    """
    low, high = 0, latest_block
    
    while low < high:
        mid = (low + high) // 2
        block = w3.eth.get_block(mid)
        
        if block['timestamp'] < timestamp:
            low = mid + 1
        else:
            high = mid
    
    return low


def get_market_block_range(w3: Web3, event_data: dict) -> Tuple[int, int]:
    """
    Determine the block range for the market based on event timestamps.
    """
    latest_block = w3.eth.block_number
    
    # Try to get market creation time from event data
    start_timestamp = None
    end_timestamp = None
    
    # Check various timestamp fields
    if 'startDate' in event_data:
        start_timestamp = int(pd.to_datetime(event_data['startDate']).timestamp())
    elif 'createdAt' in event_data:
        start_timestamp = int(pd.to_datetime(event_data['createdAt']).timestamp())
    
    if 'endDate' in event_data:
        end_timestamp = int(pd.to_datetime(event_data['endDate']).timestamp())
    elif 'closed' in event_data and event_data.get('closed'):
        end_timestamp = int(time.time())
    
    # Default to last 90 days if we can't determine
    if start_timestamp is None:
        start_timestamp = int(time.time()) - (90 * 24 * 60 * 60)
    
    # Convert timestamps to blocks
    start_block = get_block_from_timestamp(w3, start_timestamp, latest_block)
    end_block = latest_block if end_timestamp is None else get_block_from_timestamp(w3, end_timestamp, latest_block)
    
    return start_block, end_block


# -----------------------------
# Step 4: Fetch all trade logs
# -----------------------------
def fetch_logs_in_chunks(
    w3: Web3,
    from_block: int,
    to_block: int,
    address: str,
    event_signature: str,
    chunk_size: int = 2000,
    progress: bool = True,
    debug: bool = False,
    max_blocks: Optional[int] = None,
    checkpoint_path: Optional[str] = None,
    resume: bool = True,
) -> List[Dict]:
    """
    Fetch eth_getLogs in chunks to avoid rate limits and block range restrictions.
    """
    all_logs = []
    current_block = from_block
    resume_msg: Optional[str] = None

    if resume and checkpoint_path and os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path, "r") as f:
                data = json.load(f)
            last_block = int(data.get("last_block", -1))
            if from_block <= last_block < to_block:
                current_block = last_block + 1
                resume_msg = (
                    f"Resuming from checkpoint at block {last_block} "
                    f"(next {current_block})"
                )
        except Exception:
            resume_msg = f"Failed to read checkpoint {checkpoint_path}; starting fresh"

    if max_blocks is not None:
        if max_blocks <= 0:
            return []
        to_block = min(to_block, current_block + max_blocks - 1)

    total_blocks = max(0, to_block - current_block + 1)
    pbar = (
        tqdm(
            total=total_blocks,
            unit="blk",
            desc="Querying blocks",
            dynamic_ncols=True,
        )
        if progress and tqdm is not None and total_blocks > 0
        else None
    )

    def _log(msg: str) -> None:
        if pbar is not None:
            tqdm.write(msg)
        else:
            print(msg)

    def _dbg(msg: str) -> None:
        if debug:
            _log(msg)

    if resume_msg:
        _log(resume_msg)

    if total_blocks <= 0:
        _log("No blocks to scan (checkpoint already at or beyond end).")
        return []

    if pbar is None:
        _log(f"Fetching logs from block {current_block} to {to_block}...")
    
    def _write_checkpoint(last_block: int) -> None:
        if not checkpoint_path:
            return
        payload = {
            "last_block": last_block,
            "from_block": from_block,
            "to_block": to_block,
            "updated_at": int(time.time()),
        }
        tmp_path = f"{checkpoint_path}.tmp"
        with open(tmp_path, "w") as f:
            json.dump(payload, f)
        os.replace(tmp_path, checkpoint_path)

    while current_block <= to_block:
        end_block = min(current_block + chunk_size - 1, to_block)
        
        try:
            _dbg(f"  Querying blocks {current_block} to {end_block}...")
            
            # Debug: Print what we're about to send
            from_block_hex = hex(current_block)
            to_block_hex = hex(end_block)
            checksummed_address = Web3.to_checksum_address(address)
            
            filter_params = {
                'fromBlock': from_block_hex,
                'toBlock': to_block_hex,
                'address': checksummed_address,
                'topics': [event_signature]
            }
            
            _dbg("  DEBUG - Filter params:")
            _dbg(f"    fromBlock: {from_block_hex}")
            _dbg(f"    toBlock: {to_block_hex}")
            _dbg(f"    address: {checksummed_address}")
            _dbg(f"    topics[0]: {event_signature}")
            _dbg(f"    event_signature type: {type(event_signature)}")
            _dbg(f"    event_signature length: {len(event_signature)}")
            
            logs = w3.eth.get_logs(filter_params)
            
            all_logs.extend(logs)
            _dbg(f"    Found {len(logs)} logs in this chunk")

            if pbar is not None:
                pbar.update(end_block - current_block + 1)
                pbar.set_postfix_str(f"{current_block}-{end_block} logs={len(logs)}")

            _write_checkpoint(end_block)
            
        except Exception as e:
            _log(f"    Error fetching logs: {e}")
            # Reduce chunk size and retry
            if chunk_size > 500:
                chunk_size = chunk_size // 2
                _log(f"    Reducing chunk size to {chunk_size} and retrying...")
                continue
            else:
                raise
        
        current_block = end_block + 1
        time.sleep(0.2)

    if pbar is not None:
        pbar.close()

    _log(f"Total logs fetched: {len(all_logs)}")
    return all_logs


def probe_chunk_size(
    w3: Web3,
    from_block: int,
    to_block: int,
    address: str,
    event_signature: str,
    chunk_sizes: List[int],
    max_blocks: int = 10_000,
    progress: bool = False,
    debug: bool = False,
    count_only: bool = True,
    single_request: bool = True,
) -> List[Dict[str, Any]]:
    """
    Try different chunk_size values over a limited block range to find a stable maximum.
    Returns a list of results with timing and status.

    count_only: when True, only counts logs (does not store all logs in memory)
    single_request: when True, makes one request per chunk_size to test limits quickly
    """
    results: List[Dict[str, Any]] = []
    if max_blocks <= 0:
        return results

    test_to_block = min(to_block, from_block + max_blocks - 1)
    total_blocks = max(0, test_to_block - from_block + 1)
    checksummed_address = Web3.to_checksum_address(address)

    def _get_logs_count(start_block: int, end_block: int) -> int:
        from_block_hex = hex(start_block)
        to_block_hex = hex(end_block)
        filter_params = {
            "fromBlock": from_block_hex,
            "toBlock": to_block_hex,
            "address": checksummed_address,
            "topics": [event_signature],
        }
        if debug:
            print(f"DEBUG probe fromBlock={from_block_hex} toBlock={to_block_hex}")
        logs = w3.eth.get_logs(filter_params)
        return len(logs)

    for cs in chunk_sizes:
        started = time.perf_counter()
        try:
            if single_request:
                end_block = min(from_block + cs - 1, test_to_block)
                count = _get_logs_count(from_block, end_block)
                blocks_scanned = max(0, end_block - from_block + 1)
            elif count_only:
                count = 0
                current_block = from_block
                while current_block <= test_to_block:
                    end_block = min(current_block + cs - 1, test_to_block)
                    count += _get_logs_count(current_block, end_block)
                    current_block = end_block + 1
                blocks_scanned = total_blocks
            else:
                logs = fetch_logs_in_chunks(
                    w3=w3,
                    from_block=from_block,
                    to_block=test_to_block,
                    address=address,
                    event_signature=event_signature,
                    chunk_size=cs,
                    progress=progress,
                    debug=debug,
                    max_blocks=None,
                    checkpoint_path=None,
                    resume=False,
                )
                count = len(logs)
                blocks_scanned = total_blocks
            elapsed = time.perf_counter() - started
            results.append({
                "chunk_size": cs,
                "status": "ok",
                "seconds": round(elapsed, 3),
                "blocks_scanned": blocks_scanned,
                "logs": count,
                "single_request": single_request,
                "count_only": count_only,
            })
        except Exception as e:
            elapsed = time.perf_counter() - started
            results.append({
                "chunk_size": cs,
                "status": "error",
                "seconds": round(elapsed, 3),
                "blocks_scanned": total_blocks if not single_request else min(cs, total_blocks),
                "logs": None,
                "single_request": single_request,
                "count_only": count_only,
                "error": str(e),
            })
            break

    return results


def decode_order_filled_log(log: Dict) -> Dict:
    """
    Decode an OrderFilled event log.
    
    Event structure:
    - topics[0]: event signature
    - topics[1]: orderHash (indexed)
    - topics[2]: maker (indexed)
    - topics[3]: taker (indexed)
    - data: makerAssetId, takerAssetId, makerAmountFilled, takerAmountFilled, fee
    """
    # Decode the data field (non-indexed parameters)
    data = log['data']

    # Normalize data payload for decode()
    if isinstance(data, str):
        payload = bytes.fromhex(data[2:] if data.startswith("0x") else data)
    else:
        # HexBytes/bytes/bytearray
        payload = bytes(data)

    decoded_data = decode(
        ['uint256', 'uint256', 'uint256', 'uint256', 'uint256'],
        payload,
    )
    
    return {
        'orderHash': log['topics'][1].hex(),
        'maker': '0x' + log['topics'][2].hex()[-40:],  # Last 40 chars (20 bytes)
        'taker': '0x' + log['topics'][3].hex()[-40:],
        'makerAssetId': decoded_data[0],
        'takerAssetId': decoded_data[1],
        'makerAmountFilled': decoded_data[2],
        'takerAmountFilled': decoded_data[3],
        'fee': decoded_data[4]
    }


def filter_logs_for_market(
    logs: List[Dict],
    token_ids: List[str],
    w3: Web3
) -> List[Dict]:
    """
    Filter logs to only include trades for our specific market tokens.
    """
    # Convert token IDs to integers
    token_ids_int = [int(tid, 16) if tid.startswith('0x') else int(tid) for tid in token_ids]
    
    relevant_logs = []
    
    print(f"Filtering for token IDs: {token_ids_int}")
    
    for log in logs:
        try:
            decoded = decode_order_filled_log(log)
            
            # Check if either asset in the trade matches our tokens
            if (decoded['makerAssetId'] in token_ids_int or 
                decoded['takerAssetId'] in token_ids_int):
                
                # Add block info to the decoded log
                decoded['blockNumber'] = log['blockNumber']
                decoded['transactionHash'] = log['transactionHash'].hex()
                decoded['logIndex'] = log['logIndex']
                
                relevant_logs.append(decoded)
                
        except Exception as e:
            print(f"Error decoding log: {e}")
            continue
    
    print(f"Found {len(relevant_logs)} trades for this market")
    return relevant_logs


# -----------------------------
# Step 5: Convert to DataFrame
# -----------------------------
def calculate_trade_details(
    trade: Dict,
    token_ids: List[str],
    outcomes: List[str],
    w3: Web3
) -> Dict:
    """
    Calculate trade direction, outcome, price, and size.
    """
    token_ids_int = [int(tid, 16) if tid.startswith('0x') else int(tid) for tid in token_ids]
    
    # Determine which token was bought
    maker_asset = trade['makerAssetId']
    taker_asset = trade['takerAssetId']
    
    # The taker receives makerAssetId and gives takerAssetId
    # So if makerAssetId is one of our outcome tokens, taker is BUYING that outcome
    if maker_asset in token_ids_int:
        bought_token_idx = token_ids_int.index(maker_asset)
        outcome_bought = outcomes[bought_token_idx] if bought_token_idx < len(outcomes) else f"Outcome_{bought_token_idx}"
        side = "BUY"
        
        # Size is the amount of outcome tokens bought
        size = trade['makerAmountFilled']
        
        # Price = USDC paid / tokens received
        # takerAmountFilled is USDC (6 decimals), makerAmountFilled is outcome tokens (6 decimals)
        if size > 0:
            price = trade['takerAmountFilled'] / size
        else:
            price = 0
            
    elif taker_asset in token_ids_int:
        sold_token_idx = token_ids_int.index(taker_asset)
        outcome_bought = outcomes[sold_token_idx] if sold_token_idx < len(outcomes) else f"Outcome_{sold_token_idx}"
        side = "SELL"
        
        # Size is the amount of outcome tokens sold
        size = trade['takerAmountFilled']
        
        # Price = USDC received / tokens sold
        if size > 0:
            price = trade['makerAmountFilled'] / size
        else:
            price = 0
    else:
        # Shouldn't happen if we filtered correctly
        outcome_bought = "Unknown"
        side = "UNKNOWN"
        size = 0
        price = 0
    
    # Get timestamp from block
    try:
        block = w3.eth.get_block(trade['blockNumber'])
        timestamp = block['timestamp']
        datetime_str = datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S')
    except:
        timestamp = 0
        datetime_str = "Unknown"
    
    return {
        'timestamp': timestamp,
        'datetime': datetime_str,
        'block_number': trade['blockNumber'],
        'tx_hash': trade['transactionHash'],
        'maker': trade['maker'],
        'taker': trade['taker'],
        'side': side,
        'outcome': outcome_bought,
        'size': size / 1e6,  # Convert from 6 decimals
        'price': price,
        'fee': trade['fee'] / 1e6,  # Convert from 6 decimals
        'orderHash': trade['orderHash']
    }


def trades_to_dataframe(
    trades: List[Dict],
    token_ids: List[str],
    outcomes: List[str],
    w3: Web3
) -> pd.DataFrame:
    """
    Convert decoded trades to a pandas DataFrame with all details.
    """
    print("Converting trades to DataFrame...")
    
    processed_trades = []
    for trade in trades:
        try:
            details = calculate_trade_details(trade, token_ids, outcomes, w3)
            processed_trades.append(details)
        except Exception as e:
            print(f"Error processing trade {trade.get('transactionHash', 'unknown')}: {e}")
            continue
    
    df = pd.DataFrame(processed_trades)
    
    # Sort by timestamp
    if not df.empty:
        df = df.sort_values('timestamp').reset_index(drop=True)
    
    return df

from web3 import Web3
from web3.middleware import ExtraDataToPOAMiddleware

# -----------------------------
# Main execution function
# -----------------------------
def fetch_all_market_trades(
    event_id: int,
    max_blocks: Optional[int] = None,
    checkpoint_path: Optional[str] = None,
    resume: bool = True,
) -> pd.DataFrame:
    """
    Complete pipeline: event_id -> all historical trades DataFrame
    """
    print(f"\n{'='*60}")
    print(f"Fetching all trades for event_id: {event_id}")
    print(f"{'='*60}\n")
    
    # Step 1 & 2: Get event and select moneyline market
    print("Step 1-2: Fetching event and selecting moneyline market...")
    with requests.Session() as s:
        ev = fetch_event_by_id(s, event_id)
        ml = _pick_moneyline_market(ev)
        condition_id = _extract_condition_id(ml)
        outcomes = _extract_outcomes(ml)
        token_ids = _extract_token_ids(ml)
    
    print(f"  Event: {ev.get('title', 'Unknown')}")
    print(f"  Question: {ml.get('question', 'Unknown')}")
    print(f"  Condition ID: {condition_id}")
    print(f"  Outcomes: {outcomes}")
    print(f"  Token IDs: {token_ids}")
    
    if not token_ids:
        raise ValueError("No token IDs found for this market")

    # Step 3: Connect to blockchain and get block range
    print("\nStep 3: Connecting to Polygon via drpc.org...")
    w3 = Web3(Web3.HTTPProvider(DRPC_URL))

    # IMPORTANT: Inject PoA middleware for Polygon
    w3.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)

    if not w3.is_connected():
        raise ConnectionError("Failed to connect to Polygon RPC")

    print(f"  Connected! Latest block: {w3.eth.block_number}")
    
    start_block, end_block = get_market_block_range(w3, ev)
    print(f"  Block range: {start_block} to {end_block} ({end_block - start_block:,} blocks)")
    
    # Step 4: Fetch all OrderFilled events
    print("\nStep 4: Fetching all OrderFilled events from CTF Exchange...")

    # Compute event signature and ensure it has 0x prefix
    order_filled_sig = Web3.keccak(text="OrderFilled(bytes32,address,address,uint256,uint256,uint256,uint256,uint256)").hex()

    # Make sure it has 0x prefix
    if not order_filled_sig.startswith('0x'):
        order_filled_sig = '0x' + order_filled_sig

    print(f"  OrderFilled signature: {order_filled_sig}")

    if checkpoint_path is None and resume:
        checkpoint_path = f"checkpoint_event_{event_id}.json"

    all_logs = fetch_logs_in_chunks(
        w3=w3,
        from_block=start_block,
        to_block=end_block,
        address=CTF_EXCHANGE_ADDRESS,
        event_signature=order_filled_sig,
        chunk_size=2000,
        max_blocks=max_blocks,
        checkpoint_path=checkpoint_path,
        resume=resume,
    )

    # Filter for our specific market
    print("\nFiltering logs for our specific market tokens...")
    market_trades = filter_logs_for_market(all_logs, token_ids, w3)
    
    # Step 5: Convert to DataFrame
    print("\nStep 5: Converting to DataFrame...")
    df = trades_to_dataframe(market_trades, token_ids, outcomes, w3)
    
    print(f"\n{'='*60}")
    print(f"COMPLETE! Found {len(df)} trades for this market")
    print(f"{'='*60}\n")
    
    return df


# -----------------------------
# Usage
# -----------------------------
if __name__ == "__main__":
    event_id = 197566
    
    df = fetch_all_market_trades(event_id)
    
    # Display results
    print("\nFirst 10 trades:")
    print(df.head(10).to_string())
    
    print("\nDataFrame info:")
    print(df.info())
    
    print("\nTrade summary:")
    print(df.groupby(['side', 'outcome']).agg({
        'size': ['count', 'sum'],
        'price': ['mean', 'min', 'max']
    }))
    
    # Save to CSV
    output_file = f"market_trades_{event_id}.csv"
    df.to_csv(output_file, index=False)
    print(f"\nSaved to {output_file}")
