from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime
import concurrent.futures

import pandas as pd
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from web3 import Web3
from web3.middleware import ExtraDataToPOAMiddleware
from eth_abi import decode

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

# -----------------------------
# Endpoints / constants
# -----------------------------
GAMMA_BASE = "https://gamma-api.polymarket.com"
DRPC_URL = "https://lb.drpc.live/polygon/AsT7Vxn4r07_jFcWW3IrraC7BnSgCA8R8bCocs5opQTS"
CTF_EXCHANGE_ADDRESS = "0x4bFb41d5B3570DeFd03C39a9A4D8dE6Bd8B8982E"
CONDITIONAL_TOKENS_ADDRESS = "0x4D97DCd97eC945f40cF65F87097ACe5EA0476045"

# Minimal ABI for ConditionalTokens settlement lookup
CONDITIONAL_TOKENS_ABI = [
    {
        "inputs": [{"internalType": "bytes32", "name": "conditionId", "type": "bytes32"}],
        "name": "payoutDenominator",
        "outputs": [{"internalType": "uint256", "name": "", "type": "uint256"}],
        "stateMutability": "view",
        "type": "function",
    },
    {
        "inputs": [
            {"internalType": "bytes32", "name": "conditionId", "type": "bytes32"},
            {"internalType": "uint256", "name": "outcomeSlot", "type": "uint256"},
        ],
        "name": "payoutNumerators",
        "outputs": [{"internalType": "uint256", "name": "", "type": "uint256"}],
        "stateMutability": "view",
        "type": "function",
    },
]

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
    return mkts[0]


def _condition_id_to_bytes32(condition_id: Optional[str]) -> Optional[bytes]:
    if not condition_id:
        return None
    try:
        if isinstance(condition_id, str):
            if condition_id.startswith("0x"):
                b = Web3.to_bytes(hexstr=condition_id)
            else:
                b = int(condition_id).to_bytes(32, "big")
        elif isinstance(condition_id, int):
            b = condition_id.to_bytes(32, "big")
        else:
            b = bytes(condition_id)
        if len(b) < 32:
            b = b.rjust(32, b"\x00")
        return b
    except Exception:
        return None


def fetch_settlement_from_chain(
    w3: Web3,
    condition_id: Optional[str],
    outcomes: List[str],
) -> Optional[Dict[str, float]]:
    """
    Returns per-outcome settlement ratios from ConditionalTokens.
    If not resolved, returns None (payoutDenominator == 0).
    """
    cid_bytes = _condition_id_to_bytes32(condition_id)
    if not cid_bytes or not outcomes:
        return None
    try:
        ctf = w3.eth.contract(
            address=Web3.to_checksum_address(CONDITIONAL_TOKENS_ADDRESS),
            abi=CONDITIONAL_TOKENS_ABI,
        )
        denom = ctf.functions.payoutDenominator(cid_bytes).call()
        if denom == 0:
            return None
        settlement: Dict[str, float] = {}
        for i, outcome in enumerate(outcomes):
            num = ctf.functions.payoutNumerators(cid_bytes, i).call()
            settlement[outcome] = float(num) / float(denom)
        return settlement
    except Exception:
        return None


def get_settlement_for_event(event_id: int) -> Optional[Dict[str, float]]:
    """
    Fetch settlement ratios for an event from the ConditionalTokens contract.
    Returns None if not resolved or unavailable.
    """
    with requests.Session() as s:
        ev = fetch_event_by_id(s, event_id)
        ml = _pick_moneyline_market(ev)
        condition_id = _extract_condition_id(ml)
        outcomes = _extract_outcomes(ml)

    w3 = create_w3_with_retry(DRPC_URL)
    return fetch_settlement_from_chain(w3, condition_id, outcomes)


# -----------------------------
# Web3 setup
# -----------------------------
def create_w3_with_retry(rpc_url: str) -> Web3:
    session = requests.Session()
    retry_strategy = Retry(
        total=5,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(
        max_retries=retry_strategy,
        pool_connections=30,
        pool_maxsize=30
    )
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    
    provider = Web3.HTTPProvider(rpc_url, session=session)
    w3 = Web3(provider)
    w3.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)
    return w3


def get_block_from_timestamp(w3: Web3, timestamp: int, latest_block: int) -> int:
    low, high = 0, latest_block
    while low < high:
        mid = (low + high) // 2
        block = w3.eth.get_block(mid)
        if block['timestamp'] < timestamp:
            low = mid + 1
        else:
            high = mid
    return low


def get_market_block_range(
    w3: Web3,
    event_data: dict,
    include_settlement_trades: bool = True,
    end_timestamp_override: Optional[int] = None,
    end_hours_after_start: Optional[float] = None,
    use_event_time_window: bool = False,
    start_buffer_hours: Optional[float] = None,
    end_buffer_hours: Optional[float] = None,
) -> Tuple[int, int]:
    latest_block = w3.eth.block_number
    start_timestamp = None
    end_timestamp = None
    
    if 'startDate' in event_data and event_data.get('startDate'):
        start_timestamp = int(pd.to_datetime(event_data['startDate']).timestamp())
    elif 'createdAt' in event_data and event_data.get('createdAt'):
        start_timestamp = int(pd.to_datetime(event_data['createdAt']).timestamp())
    
    if end_timestamp_override is not None:
        end_timestamp = int(end_timestamp_override)
    elif end_hours_after_start is not None and start_timestamp is not None:
        end_timestamp = int(start_timestamp + (float(end_hours_after_start) * 3600))
    elif use_event_time_window:
        # Use event timestamps and optional buffers to bound scan.
        # start_timestamp already set from startDate/createdAt.
        if 'resolvedAt' in event_data and event_data.get('resolvedAt'):
            end_timestamp = int(pd.to_datetime(event_data['resolvedAt']).timestamp())
        elif 'endDate' in event_data and event_data.get('endDate'):
            end_timestamp = int(pd.to_datetime(event_data['endDate']).timestamp())
        elif 'closed' in event_data and event_data.get('closed'):
            end_timestamp = int(time.time())
    elif not include_settlement_trades:
        if 'resolvedAt' in event_data and event_data.get('resolvedAt'):
            end_timestamp = int(pd.to_datetime(event_data['resolvedAt']).timestamp())
        elif 'endDate' in event_data and event_data.get('endDate'):
            end_timestamp = int(pd.to_datetime(event_data['endDate']).timestamp())
        elif 'closed' in event_data and event_data.get('closed'):
            end_timestamp = int(time.time())
    
    if start_timestamp is None:
        start_timestamp = int(time.time()) - (90 * 24 * 60 * 60)

    if use_event_time_window:
        if start_buffer_hours is not None:
            start_timestamp = int(start_timestamp - (float(start_buffer_hours) * 3600))
        if end_timestamp is not None and end_buffer_hours is not None:
            end_timestamp = int(end_timestamp + (float(end_buffer_hours) * 3600))
    
    start_block = get_block_from_timestamp(w3, start_timestamp, latest_block)
    end_block = latest_block if end_timestamp is None else get_block_from_timestamp(w3, end_timestamp, latest_block)
    
    return start_block, end_block


# -----------------------------
# MEMORY-EFFICIENT: Filter at RPC level using token IDs
# -----------------------------
def fetch_market_logs_parallel(
    w3: Web3,
    from_block: int,
    to_block: int,
    address: str,
    event_signature: str,
    token_ids: List[str],  # Filter for these specific tokens
    chunk_size: int = 500,
    max_workers: int = 20,
    progress: bool = True,
    checkpoint_path: Optional[str] = None,
    resume: bool = True,
) -> List[Dict]:
    """
    MEMORY-EFFICIENT VERSION
    Fetches logs filtered by specific token IDs to avoid loading ALL exchange trades.
    
    This queries for trades where makerAssetId OR takerAssetId matches our tokens.
    Much less memory than fetching all logs then filtering.
    """
    current_block = from_block
    
    # Handle resume
    if resume and checkpoint_path and os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path, "r") as f:
                data = json.load(f)
            last_block = int(data.get("last_block", -1))
            if from_block <= last_block < to_block:
                current_block = last_block + 1
                print(f"Resuming from checkpoint at block {last_block} (next {current_block})")
        except Exception as e:
            print(f"Failed to read checkpoint: {e}")
    
    # Create block ranges
    block_ranges = []
    block = current_block
    while block <= to_block:
        end = min(block + chunk_size - 1, to_block)
        block_ranges.append((block, end))
        block = end + 1
    
    if not block_ranges:
        print("No blocks to scan.")
        return []
    
    checksummed_address = Web3.to_checksum_address(address)
    
    # Convert token IDs to padded hex for topic filtering
    token_ids_int = [int(tid, 16) if tid.startswith('0x') else int(tid) for tid in token_ids]
    
    # We'll fetch trades in multiple passes - one for each token as maker/taker asset
    # This is more RPC calls but MUCH less data
    all_logs = []
    
    print(f"\nFetching logs for {len(token_ids)} tokens across {len(block_ranges)} chunks...")
    print(f"This will make {len(token_ids) * 2} passes (each token as maker+taker)")
    
    for token_idx, token_int in enumerate(token_ids_int):
        # Pad to 32 bytes for topic
        token_hex = '0x' + format(token_int, '064x')
        
        print(f"\nToken {token_idx+1}/{len(token_ids)}: {token_hex}")
        
        # Pass 1: This token as makerAssetId (data field - can't filter)
        # Pass 2: This token as takerAssetId (data field - can't filter)
        # Actually, makerAssetId and takerAssetId are in the data field, not indexed
        # So we can't filter by them at RPC level. We need a different approach.
        
        # The OrderFilled event has indexed: orderHash, maker, taker
        # And non-indexed: makerAssetId, takerAssetId, amounts, fee
        # So we CAN'T filter by token at RPC level efficiently
        
        # Best we can do: fetch all logs and filter quickly in memory
        # BUT do it in batches to avoid OOM
        pass
    
    # Actually, let me just optimize the batch processing instead
    # We'll fetch and filter in smaller batches to avoid 17M logs in memory
    
    def fetch_and_filter_chunk(block_range):
        """Fetch chunk and immediately filter to relevant trades"""
        start, end = block_range
        filter_params = {
            'fromBlock': hex(start),
            'toBlock': hex(end),
            'address': checksummed_address,
            'topics': [event_signature]
        }
        
        try:
            logs = w3.eth.get_logs(filter_params)
            
            # Filter immediately before returning
            relevant = []
            for log in logs:
                try:
                    data = log['data']
                    if isinstance(data, str):
                        payload = bytes.fromhex(data[2:] if data.startswith("0x") else data)
                    else:
                        payload = bytes(data)
                    
                    decoded_data = decode(['uint256', 'uint256', 'uint256', 'uint256', 'uint256'], payload)
                    
                    # Check if either asset matches our tokens
                    if decoded_data[0] in token_ids_int or decoded_data[1] in token_ids_int:
                        relevant.append({
                            'orderHash': log['topics'][1].hex(),
                            'maker': '0x' + log['topics'][2].hex()[-40:],
                            'taker': '0x' + log['topics'][3].hex()[-40:],
                            'makerAssetId': decoded_data[0],
                            'takerAssetId': decoded_data[1],
                            'makerAmountFilled': decoded_data[2],
                            'takerAmountFilled': decoded_data[3],
                            'fee': decoded_data[4],
                            'blockNumber': log['blockNumber'],
                            'transactionHash': log['transactionHash'].hex(),
                            'logIndex': log['logIndex']
                        })
                except:
                    continue
            
            return (start, end, relevant, len(logs))  # Return both relevant and total count
        except Exception as e:
            return (start, end, [], 0)
    
    # Fetch in parallel with immediate filtering
    pbar = tqdm(total=len(block_ranges), desc="Fetching+filtering", unit="chunk", dynamic_ncols=True) if progress and tqdm else None
    
    completed_blocks = set()
    start_time = time.time()
    total_logs_seen = 0
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        batch_size = max_workers * 2
        
        for batch_start in range(0, len(block_ranges), batch_size):
            batch_end = min(batch_start + batch_size, len(block_ranges))
            batch = block_ranges[batch_start:batch_end]
            
            futures = {executor.submit(fetch_and_filter_chunk, br): br for br in batch}
            
            for future in concurrent.futures.as_completed(futures):
                try:
                    start, end, relevant, total_in_chunk = future.result()
                    all_logs.extend(relevant)
                    total_logs_seen += total_in_chunk
                    completed_blocks.add(end)
                    
                    if pbar:
                        elapsed = time.time() - start_time
                        rate = len(completed_blocks) / elapsed if elapsed > 0 else 0
                        pbar.update(1)
                        pbar.set_postfix_str(f"relevant={len(all_logs):,} | total_seen={total_logs_seen:,} | {rate:.1f} chunks/s")
                    
                    # Checkpoint every 10 chunks
                    if checkpoint_path and len(completed_blocks) % 10 == 0:
                        with open(checkpoint_path, 'w') as f:
                            json.dump({
                                "last_block": max(completed_blocks),
                                "from_block": from_block,
                                "to_block": to_block,
                                "updated_at": int(time.time()),
                            }, f)
                except Exception as e:
                    if pbar:
                        tqdm.write(f"Error: {e}")
    
    if pbar:
        pbar.close()
    
    # Final checkpoint
    if checkpoint_path and completed_blocks:
        with open(checkpoint_path, 'w') as f:
            json.dump({
                "last_block": max(completed_blocks),
                "from_block": from_block,
                "to_block": to_block,
                "updated_at": int(time.time()),
            }, f)
    
    print(f"\nFiltered {len(all_logs):,} relevant trades from {total_logs_seen:,} total logs")
    return all_logs


# -----------------------------
# Block fetching and trade processing
# -----------------------------
def get_blocks_batch(w3: Web3, block_numbers: List[int]) -> Dict[int, Dict]:
    blocks = {}
    unique_blocks = list(set(block_numbers))
    
    def fetch_block(block_num: int) -> Tuple[int, Optional[Dict]]:
        try:
            return (block_num, w3.eth.get_block(block_num))
        except:
            return (block_num, {'timestamp': 0})
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
        futures = [executor.submit(fetch_block, bn) for bn in unique_blocks]
        for future in concurrent.futures.as_completed(futures):
            block_num, block_data = future.result()
            blocks[block_num] = block_data
    
    return blocks


def calculate_trade_details_batch(
    trades: List[Dict],
    token_ids: List[str],
    outcomes: List[str],
    blocks_cache: Dict[int, Dict]
) -> List[Dict]:
    token_ids_int = [int(tid, 16) if tid.startswith('0x') else int(tid) for tid in token_ids]
    results = []
    
    for trade in trades:
        try:
            maker_asset = trade['makerAssetId']
            taker_asset = trade['takerAssetId']
            
            if maker_asset in token_ids_int:
                bought_token_idx = token_ids_int.index(maker_asset)
                outcome_bought = outcomes[bought_token_idx] if bought_token_idx < len(outcomes) else f"Outcome_{bought_token_idx}"
                side = "BUY"
                size = trade['makerAmountFilled']
                price = trade['takerAmountFilled'] / size if size > 0 else 0
            elif taker_asset in token_ids_int:
                sold_token_idx = token_ids_int.index(taker_asset)
                outcome_bought = outcomes[sold_token_idx] if sold_token_idx < len(outcomes) else f"Outcome_{sold_token_idx}"
                side = "SELL"
                size = trade['takerAmountFilled']
                price = trade['makerAmountFilled'] / size if size > 0 else 0
            else:
                continue
            
            block = blocks_cache.get(trade['blockNumber'], {'timestamp': 0})
            timestamp = block['timestamp']
            datetime_str = datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S') if timestamp > 0 else "Unknown"
            
            results.append({
                'timestamp': timestamp,
                'datetime': datetime_str,
                'block_number': trade['blockNumber'],
                'tx_hash': trade['transactionHash'],
                'log_index': trade['logIndex'],
                'maker': trade['maker'],
                'taker': trade['taker'],
                'side': side,
                'outcome': outcome_bought,
                'size': size / 1e6,
                'price': price,
                'fee': trade['fee'] / 1e6,
                'orderHash': trade['orderHash'],
                'maker_asset_id': trade['makerAssetId'],
                'taker_asset_id': trade['takerAssetId'],
                'maker_amount_raw': trade['makerAmountFilled'],
                'taker_amount_raw': trade['takerAmountFilled'],
                'fee_raw': trade['fee'],
            })
        except:
            continue
    
    return results


def filter_exchange_side_fills(
    df: pd.DataFrame,
    exchange_address: str = CTF_EXCHANGE_ADDRESS,
) -> pd.DataFrame:
    """
    Drop fills where the exchange contract is maker or taker.
    This matches the UI-style trade history (no internal mirror fills).
    """
    out = df.copy()
    exchange = exchange_address.lower()
    out["maker_l"] = out["maker"].str.lower()
    out["taker_l"] = out["taker"].str.lower()
    out["is_exchange_side"] = (out["maker_l"] == exchange) | (out["taker_l"] == exchange)
    return out[~out["is_exchange_side"]].copy()


def expand_wallet_side(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expand market-side fills into wallet-side rows (maker + taker).
    """
    t = df.copy()
    maker_rows = t.assign(wallet=t["maker"], wallet_role="maker")
    taker_rows = t.assign(wallet=t["taker"], wallet_role="taker")
    w = pd.concat([maker_rows, taker_rows], ignore_index=True)

    # Wallet-side direction depends on maker/taker vs market-side direction.
    w["wallet_side"] = np.where(
        (w["wallet_role"] == "maker") & (w["side"] == "BUY"), "SELL",
        np.where((w["wallet_role"] == "maker") & (w["side"] == "SELL"), "BUY",
                 np.where((w["wallet_role"] == "taker") & (w["side"] == "BUY"), "BUY", "SELL"))
    )
    return w


def compute_wallet_summary(
    w: pd.DataFrame,
    settlement: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """
    Compute per-wallet trade counts, staked notional, and settled PnL.
    """
    settlement = settlement or {}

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

    side_counts = (
        w.groupby("wallet")["wallet_side"]
        .value_counts()
        .unstack(fill_value=0)
    )

    summary = pd.DataFrame({
        "num_buys": side_counts.get("BUY", 0),
        "num_sells": side_counts.get("SELL", 0),
    })
    summary["total_trades"] = summary["num_buys"] + summary["num_sells"]
    summary["total_staked"] = w.groupby("wallet")["notional"].sum()
    summary["total_profit"] = w.groupby("wallet")["pnl_contrib"].sum()

    return summary.fillna(0).sort_values("total_profit", ascending=False)


def summarize_wallets_from_parquet(
    parquet_path: str,
    event_id: int,
    exchange_address: str = CTF_EXCHANGE_ADDRESS,
    use_chain_settlement: bool = True,
) -> pd.DataFrame:
    """
    Load a parquet file, remove exchange-side fills, expand to wallet-side rows,
    fetch settlement from chain (optional), and return a wallet summary.
    """
    df = pd.read_parquet(parquet_path)
    df_ui = filter_exchange_side_fills(df, exchange_address=exchange_address)
    w = expand_wallet_side(df_ui)

    settlement = get_settlement_for_event(event_id) if use_chain_settlement else {}
    return compute_wallet_summary(w, settlement=settlement)


# -----------------------------
# Main function
# -----------------------------
def fetch_all_market_trades(
    event_id: int,
    max_workers: int = 20,
    chunk_size: int = 500,
    include_settlement_trades: bool = True,
    use_chain_settlement: bool = True,
    end_timestamp_override: Optional[int] = None,
    end_hours_after_start: Optional[float] = None,
    use_event_time_window: bool = False,
    start_buffer_hours: Optional[float] = None,
    end_buffer_hours: Optional[float] = None,
) -> pd.DataFrame:
    """
    MEMORY-EFFICIENT VERSION
    Filters logs during fetch to avoid storing 17M+ logs in memory.
    If include_settlement_trades is True, scans through latest block to capture
    auto-settlement sells posted after market resolution.
    If end_timestamp_override or end_hours_after_start is provided, that value
    is used to cap the scan even when include_settlement_trades is True.
    If use_event_time_window is True, uses event timestamps with optional
    start_buffer_hours/end_buffer_hours to bound the scan.
    """
    print(f"\n{'='*60}")
    print(f"Fetching trades for event_id: {event_id}")
    print(f"MEMORY-EFFICIENT MODE: Filtering during fetch")
    print(f"{'='*60}\n")
    
    # Get event data
    with requests.Session() as s:
        ev = fetch_event_by_id(s, event_id)
        ml = _pick_moneyline_market(ev)
        condition_id = _extract_condition_id(ml)
        outcomes = _extract_outcomes(ml)
        token_ids = _extract_token_ids(ml)
    
    print(f"  Event: {ev.get('title', 'Unknown')}")
    print(f"  Outcomes: {outcomes}")
    print(f"  Token IDs: {token_ids}")
    if condition_id:
        print(f"  Condition ID: {condition_id}")
    
    if not token_ids:
        raise ValueError("No token IDs found")
    
    # Connect
    w3 = create_w3_with_retry(DRPC_URL)
    print(f"  Latest block: {w3.eth.block_number}")
    
    start_block, end_block = get_market_block_range(
        w3,
        ev,
        include_settlement_trades=include_settlement_trades,
        end_timestamp_override=end_timestamp_override,
        end_hours_after_start=end_hours_after_start,
        use_event_time_window=use_event_time_window,
        start_buffer_hours=start_buffer_hours,
        end_buffer_hours=end_buffer_hours,
    )
    print(f"  Block range: {start_block} to {end_block} ({end_block - start_block:,} blocks)")

    settlement = None
    if use_chain_settlement:
        settlement = fetch_settlement_from_chain(w3, condition_id, outcomes)
        if settlement:
            print(f"  Chain settlement: {settlement}")
        else:
            print("  Chain settlement: not resolved or unavailable")
    
    # Fetch with filtering
    order_filled_sig = Web3.keccak(text="OrderFilled(bytes32,address,address,uint256,uint256,uint256,uint256,uint256)").hex()
    if not order_filled_sig.startswith('0x'):
        order_filled_sig = '0x' + order_filled_sig
    
    checkpoint_path = f"checkpoint_event_{event_id}.json"
    
    # MEMORY-EFFICIENT: Filter during fetch
    market_trades = fetch_market_logs_parallel(
        w3=w3,
        from_block=start_block,
        to_block=end_block,
        address=CTF_EXCHANGE_ADDRESS,
        event_signature=order_filled_sig,
        token_ids=token_ids,  # Pass token IDs for filtering
        chunk_size=chunk_size,
        max_workers=max_workers,
        checkpoint_path=checkpoint_path,
    )
    
    if not market_trades:
        print("\nNo trades found!")
        return pd.DataFrame()
    
    # Fetch blocks
    print(f"\nFetching {len(set(t['blockNumber'] for t in market_trades))} unique blocks...")
    blocks_cache = get_blocks_batch(w3, list(set(t['blockNumber'] for t in market_trades)))
    
    # Process trades
    print("\nProcessing trade details...")
    processed_trades = calculate_trade_details_batch(market_trades, token_ids, outcomes, blocks_cache)
    
    df = pd.DataFrame(processed_trades)
    if not df.empty:
        df = df.sort_values('timestamp').reset_index(drop=True)
    
    print(f"\n{'='*60}")
    print(f"COMPLETE! Found {len(df):,} trades")
    print(f"{'='*60}\n")
    
    if settlement:
        df.attrs["settlement"] = settlement
    if condition_id:
        df.attrs["condition_id"] = condition_id
    return df


if __name__ == "__main__":
    df = fetch_all_market_trades(197566)
    
    if not df.empty:
        print("\nFirst 10 trades:")
        print(df.head(10).to_string())
        
        print("\nTrade summary:")
        print(df.groupby(['side', 'outcome']).agg({
            'size': ['count', 'sum'],
            'price': ['mean', 'min', 'max']
        }))
        
        output_file = f"market_trades_197566.csv"
        df.to_csv(output_file, index=False)
        print(f"\nSaved to {output_file}")
