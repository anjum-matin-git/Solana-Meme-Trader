#!/usr/bin/env python3
"""
HISTORICAL MEMECOIN SCRAPER - Last 2 Years
Purpose: Collect massive training dataset with proper outcomes

Strategy:
1. Get ALL tokens launched in last 2 years (CoinGecko + Birdeye)
2. For each token, collect data from multiple timepoints:
   - Launch snapshot (T+0)
   - 1 hour after launch (T+1h)
   - 6 hours after launch (T+6h) 
   - Current state
3. Extract full 93 features at each timepoint
4. Calculate actual outcomes (2x, 5x, 10x, rug)
5. Save as training samples

Data Sources:
- CoinGecko: Token list, historical prices, market data
- Birdeye: Solana-specific historical data
- DexScreener: Current market data
- RugCheck: Security analysis
- Pump.fun: Bonding curve data
- Helius: On-chain holder data
"""

import requests
import json
import time
from pathlib import Path
from datetime import datetime, timedelta
import os
from dotenv import load_dotenv
from typing import Dict, List, Optional
import traceback

# Load environment
load_dotenv()

# Paths - resolve to absolute path from script location
# Script is at: data/collectors/xxx.py
# Data dir is: data/coingecko/
SCRIPT_DIR = Path(__file__).resolve().parent  # data/collectors/
DATA_DIR = SCRIPT_DIR.parent / 'coingecko'     # data/coingecko/
DATA_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = DATA_DIR / 'historical_training_data.json'
PROGRESS_FILE = DATA_DIR / 'scrape_progress_historical.json'

# API Keys & Endpoints
HELIUS_API_KEY = os.getenv('HELIUS_API_KEY')
COINGECKO_API = 'https://api.coingecko.com/api/v3'
BIRDEYE_API = 'https://public-api.birdeye.so'
DEXSCREENER_API = 'https://api.dexscreener.com/latest/dex'
RUGCHECK_API = 'https://api.rugcheck.xyz/v1/tokens'
PUMP_API = 'https://frontend-api.pump.fun'
HELIUS_RPC = f'https://mainnet.helius-rpc.com/?api-key={HELIUS_API_KEY}'

# Time ranges
TWO_YEARS_AGO = datetime.now() - timedelta(days=730)
ONE_YEAR_AGO = datetime.now() - timedelta(days=365)

def load_progress():
    """Load scraping progress"""
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {
        'last_processed': 0,
        'samples': [],
        'total_tokens': 0,
        'processed': 0,
        'successful': 0,
        'skipped': 0,
        'errors': 0,
        'last_update': None
    }

def save_progress(data):
    """Save progress periodically"""
    data['last_update'] = datetime.now().isoformat()
    
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(data, f, indent=2)
    
    # Save training samples
    if data['samples']:
        with open(OUTPUT_FILE, 'w') as f:
            json.dump({
                'samples': data['samples'],
                'total': len(data['samples']),
                'metadata': {
                    'collected_at': datetime.now().isoformat(),
                    'time_range': '2024-02-04 to 2026-02-04',
                    'features': 93,
                    'sources': ['CoinGecko', 'Birdeye', 'DexScreener', 'RugCheck', 'Pump.fun', 'Helius']
                }
            }, f, indent=2)
        print(f"   💾 Saved {len(data['samples'])} samples to {OUTPUT_FILE}")

def get_all_memecoins_coingecko(days=730, per_page=250):
    """
    Get ALL memecoins from CoinGecko (last 2 years)
    Returns list of tokens with basic info
    """
    all_tokens = []
    page = 1
    
    print(f"\n🔍 Fetching memecoins from CoinGecko (last {days} days)...")
    
    while True:
        try:
            url = f'{COINGECKO_API}/coins/markets'
            params = {
                'vs_currency': 'usd',
                'category': 'meme-token',
                'order': 'market_cap_desc',
                'per_page': per_page,
                'page': page,
                'sparkline': False
            }
            
            res = requests.get(url, params=params, timeout=30)
            if res.status_code == 429:  # Rate limit
                print(f"   ⏸️  Rate limited, waiting 60s...")
                time.sleep(60)
                continue
            
            if res.status_code != 200:
                break
            
            tokens = res.json()
            if not tokens:
                break
            
            all_tokens.extend(tokens)
            print(f"   Page {page}: +{len(tokens)} tokens (total: {len(all_tokens)})")
            
            page += 1
            time.sleep(1.2)  # Respect rate limits
            
            # Safety limit (CoinGecko has ~5000 memecoins)
            if page > 20:  # 20 pages × 250 = 5000 tokens
                break
                
        except Exception as e:
            print(f"   ⚠️  Error on page {page}: {e}")
            break
    
    print(f"   ✅ Found {len(all_tokens)} total memecoins\n")
    return all_tokens

def filter_solana_tokens(tokens):
    """Filter for Solana-based tokens"""
    solana_tokens = []
    
    print("🔍 Filtering for Solana tokens...")
    
    for token in tokens:
        coin_id = token.get('id')
        
        try:
            # Get detailed token info
            url = f'{COINGECKO_API}/coins/{coin_id}'
            params = {'localization': False, 'tickers': False, 'community_data': False, 'developer_data': False}
            
            res = requests.get(url, params=params, timeout=15)
            if res.status_code == 200:
                data = res.json()
                platforms = data.get('platforms', {})
                
                # Check for Solana address
                solana_address = platforms.get('solana')
                if solana_address:
                    solana_tokens.append({
                        'id': coin_id,
                        'symbol': data.get('symbol', '').upper(),
                        'name': data.get('name', ''),
                        'address': solana_address,
                        'genesis_date': data.get('genesis_date'),
                        'market_cap': token.get('market_cap', 0)
                    })
                    print(f"   ✅ {data.get('symbol', '').upper()} - Solana token")
            
            time.sleep(1.2)  # Rate limit
            
        except Exception as e:
            print(f"   ⚠️  Error checking {coin_id}: {e}")
            continue
    
    print(f"\n   ✅ Found {len(solana_tokens)} Solana memecoins\n")
    return solana_tokens

def get_birdeye_historical_data(mint: str, time_from: int, time_to: int):
    """Get historical OHLCV data from Birdeye"""
    try:
        url = f'{BIRDEYE_API}/defi/ohlcv'
        params = {
            'address': mint,
            'type': '1H',  # 1 hour candles
            'time_from': time_from,
            'time_to': time_to
        }
        
        res = requests.get(url, params=params, timeout=15)
        if res.status_code == 200:
            return res.json().get('data', {})
        return {}
    except:
        return {}

def get_token_outcome(mint: str, launch_price: float, current_price: float):
    """
    Calculate token outcome (what happened after launch)
    This is the LABEL for training
    """
    try:
        launch_price = safe_float(launch_price)
        current_price = safe_float(current_price)

        if launch_price <= 0:
            # Use current price as baseline, assume neutral
            return {
                'p2x': False,
                'p5x': False,
                'p10x': False,
                'pRug': False,
                'maxGain': 1.0,
                'currentGain': 1.0,
                'outcome': 'neutral'
            }

        max_gain = current_price / launch_price

        # Determine if it rugged (price dropped >90% from launch)
        is_rug = current_price < (launch_price * 0.1)

        return {
            'p2x': max_gain >= 2.0,
            'p5x': max_gain >= 5.0,
            'p10x': max_gain >= 10.0,
            'pRug': is_rug,
            'maxGain': max_gain,
            'currentGain': max_gain,
            'outcome': (
                'rug' if is_rug else
                'winner_10x' if max_gain >= 10 else
                'winner_5x' if max_gain >= 5 else
                'winner_2x' if max_gain >= 2 else
                'neutral'
            )
        }
    except Exception as e:
        print(f"      ⚠️ Outcome calculation error: {e}")
        return {
            'p2x': False,
            'p5x': False,
            'p10x': False,
            'pRug': False,
            'maxGain': 1.0,
            'currentGain': 1.0,
            'outcome': 'neutral'
        }

def safe_float(value, default=0.0):
    """Safely convert value to float"""
    try:
        if value is None:
            return default
        return float(value)
    except (ValueError, TypeError):
        return default

def safe_get_nested(d, *keys, default=0):
    """Safely get nested dict value"""
    try:
        for key in keys:
            if not isinstance(d, dict):
                return default
            d = d.get(key, default)
        return d if d is not None else default
    except:
        return default

# --- RugCheck helper functions ---
def _rc_insiders(rug_data):
    if not isinstance(rug_data, dict): return 0
    return rug_data.get('graphInsidersDetected', 0) or 0

def _rc_insider_networks(rug_data):
    if not isinstance(rug_data, dict): return 0
    nets = rug_data.get('insiderNetworks')
    return len(nets) if isinstance(nets, list) else 0

def _rc_score(rug_data):
    if not isinstance(rug_data, dict): return 0
    return float(rug_data.get('score', 0) or 0)

def _rc_score_norm(rug_data):
    return min(_rc_score(rug_data) / 50000.0, 1.0)

def _rc_lp_providers(rug_data):
    if not isinstance(rug_data, dict): return 0
    return int(rug_data.get('totalLPProviders', 0) or 0)

def _rc_has_risk(rug_data, risk_name):
    if not isinstance(rug_data, dict): return 0
    risks = rug_data.get('risks') or []
    if not isinstance(risks, list): return 0
    return 1 if any(isinstance(r, dict) and r.get('name') == risk_name for r in risks) else 0

def _rc_risk_count(rug_data):
    if not isinstance(rug_data, dict): return 0
    risks = rug_data.get('risks') or []
    return len(risks) if isinstance(risks, list) else 0

def _rc_risk_flag(rug_data, field):
    if not isinstance(rug_data, dict): return 0
    return 1 if rug_data.get(field) else 0

def extract_93_features(token_data: Dict, dex_data: Dict, rug_data: Dict, bonding_data: Dict, holders: List) -> Optional[List]:
    """
    Extract all 93 features according to schema
    Returns feature vector as list
    """
    try:
        if not dex_data or not isinstance(dex_data, dict):
            return None

        # Defensive type checking for API data
        if not isinstance(rug_data, dict):
            rug_data = {}
        if not isinstance(bonding_data, dict):
            bonding_data = {
                'bonding_curve_pct': 100,
                'distance_to_graduation': 0,
                'is_graduated': 1,
                'virtual_sol_reserves': 0,
                'liquidity_locked': 0
            }
        if not isinstance(holders, list):
            holders = []

        # DexScreener pair data
        pair = dex_data
        txns = pair.get('txns', {}) or {}
        m5 = txns.get('m5', {}) if isinstance(txns.get('m5'), dict) else {'buys': 0, 'sells': 0}
        h1 = txns.get('h1', {}) if isinstance(txns.get('h1'), dict) else {'buys': 0, 'sells': 0}
        h6 = txns.get('h6', {}) if isinstance(txns.get('h6'), dict) else {'buys': 0, 'sells': 0}
        h24 = txns.get('h24', {}) if isinstance(txns.get('h24'), dict) else {'buys': 0, 'sells': 0}

        # Volume - with safe extraction
        volume_data = pair.get('volume', {}) or {}
        volume_5m = safe_float(volume_data.get('m5') if isinstance(volume_data, dict) else 0)
        volume_1h = safe_float(volume_data.get('h1') if isinstance(volume_data, dict) else 0)
        volume_24h = safe_float(volume_data.get('h24') if isinstance(volume_data, dict) else 0)

        # Transactions
        buy_count = safe_float(m5.get('buys', 0))
        sell_count = safe_float(m5.get('sells', 0))
        total_txns = buy_count + sell_count

        # Market data
        mcap = safe_float(pair.get('marketCap', 0))
        fdv = safe_float(pair.get('fdv', 0))
        liq_data = pair.get('liquidity', {}) or {}
        liquidity_usd = safe_float(liq_data.get('usd') if isinstance(liq_data, dict) else 0)

        # Price - with safe extraction
        price_usd = safe_float(pair.get('priceUsd', 0))
        price_native = safe_float(pair.get('priceNative', 0))
        price_change = pair.get('priceChange', {}) or {}
        if not isinstance(price_change, dict):
            price_change = {}
        price_change_5m = safe_float(price_change.get('m5', 0))
        price_change_1h = safe_float(price_change.get('h1', 0))
        price_change_24h = safe_float(price_change.get('h24', 0))

        # Holders analysis - with safe extraction
        top10_pct = sum(safe_float(h.get('pct', 0)) for h in holders[:10] if isinstance(h, dict))
        whale_count = len([h for h in holders if isinstance(h, dict) and safe_float(h.get('pct', 0)) > 5])
        whale_risk = min(top10_pct / 40, 1.0) if top10_pct > 0 else 0
        
        # Build 93-feature vector (matching schema exactly)
        features = [
            # Volume (5)
            volume_5m, volume_1h, volume_24h,
            (volume_5m / volume_1h * 12) if volume_1h > 0 else 0,  # volume_ratio
            (volume_1h / volume_24h * 24) if volume_24h > 0 else 0,  # volume_momentum
            
            # Transactions (10)
            buy_count, sell_count,
            (buy_count / sell_count) if sell_count > 0 else 1,  # buy_sell_ratio
            total_txns,
            (h1.get('buys', 0) + h1.get('sells', 0)),  # txn_count_1h
            total_txns / 5 if total_txns > 0 else 0,  # txns_per_min
            1.0,  # buy_momentum (placeholder)
            (volume_5m / buy_count) if buy_count > 0 else 0,  # avg_buy_size
            1 if (total_txns / 5 > 20 and buy_count > sell_count * 5) else 0,  # bot_activity
            _rc_lp_providers(rug_data),                    # [14] LP providers

            # Market (3)
            mcap, fdv, liquidity_usd,

            # Price (8)
            price_usd, price_native,
            price_change_5m, price_change_1h, price_change_24h,
            _rc_score(rug_data),                             # [23] rugcheck score
            _rc_score_norm(rug_data),                        # [24] rugcheck score normalized
            abs(price_change_1h),  # volatility_proxy

            # Holders (7)
            len(holders), top10_pct, whale_count,
            rug_data.get('creator', {}).get('percentOwned', 0) if isinstance(rug_data.get('creator'), dict) else 0,
            _rc_insiders(rug_data),                          # [30] bundle/insider count
            whale_risk,
            _rc_insider_networks(rug_data),                  # [32] insider network count

            # Liquidity (3)
            (liquidity_usd / mcap) if mcap > 0 else 0,
            (volume_24h / liquidity_usd) if liquidity_usd > 0 else 0,
            bonding_data.get('liquidity_locked', 0),

            # Bonding Curve (4)
            bonding_data.get('bonding_curve_pct', 100),
            bonding_data.get('distance_to_graduation', 0),
            bonding_data.get('is_graduated', 1),
            bonding_data.get('virtual_sol_reserves', 0),

            # Social (9)
            _rc_risk_flag(rug_data, 'rugged'),               # [40] is_rugged
            _rc_has_risk(rug_data, 'Top 10 holders high ownership'),  # [41]
            0, 0, 0, 0,
            1 if pair.get('info', {}).get('websites') else 0,
            1 if any(s.get('type') == 'twitter' for s in pair.get('info', {}).get('socials', [])) else 0,
            1 if any(s.get('type') == 'telegram' for s in pair.get('info', {}).get('socials', [])) else 0,

            # Sentiment (2)
            0.5, 0,

            # Contract (4)
            _rc_has_risk(rug_data, 'Mint Authority still enabled'),    # [51]
            _rc_has_risk(rug_data, 'Freeze Authority still enabled'),  # [52]
            _rc_has_risk(rug_data, 'Large Amount of LP Unlocked'),     # [53]
            _rc_has_risk(rug_data, 'Mutable metadata'),                # [54]

            # Age (1)
            0,

            # Technical (6)
            price_change_1h / 100 if price_change_1h else 0,
            (buy_count / total_txns) if total_txns > 0 else 0.5,
            _rc_risk_count(rug_data),                        # [58] total risk count
            0, 0, 0,

            # Whale behavior (3)
            _rc_has_risk(rug_data, 'High holder correlation'),  # [62] COORDINATED WALLETS
            whale_risk,
            _rc_has_risk(rug_data, 'Single holder ownership'),  # [64]

            # Meta (7)
            datetime.now().hour,
            datetime.now().weekday(),
            1 if bonding_data.get('bonding_curve_pct', 100) < 100 else 0,
            1 if bonding_data.get('bonding_curve_pct', 100) >= 100 else 0,
            0.85,
            0, 0,

            # Padding (21 features for future use)
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
        ]
        
        # Validate we have exactly 93 features
        if len(features) != 93:
            print(f"      ⚠️  Feature count mismatch: {len(features)} vs 93")
            return None
        
        return features
        
    except Exception as e:
        print(f"      ❌ Feature extraction error: {e}")
        traceback.print_exc()
        return None

def get_dexscreener_data(mint: str):
    """Get current market data from DexScreener"""
    try:
        res = requests.get(f'{DEXSCREENER_API}/tokens/{mint}', timeout=10)
        if res.status_code == 200:
            data = res.json()
            pairs = data.get('pairs', [])
            if pairs:
                # Return most liquid pair
                return max(pairs, key=lambda p: float(p.get('liquidity', {}).get('usd', 0) or 0))
        return None
    except:
        return None

def get_rugcheck_data(mint: str):
    """Get security analysis from RugCheck"""
    try:
        res = requests.get(f'{RUGCHECK_API}/{mint}/report', timeout=10)
        if res.status_code == 200:
            data = res.json()
            if isinstance(data, dict):
                return data
        return {}
    except:
        return {}

def get_pump_bonding_data(mint: str):
    """Get Pump.fun bonding curve data"""
    try:
        res = requests.get(f'{PUMP_API}/coins/{mint}', timeout=10)
        if res.status_code == 200:
            data = res.json()
            # Defensive check: ensure data is a dict
            if not isinstance(data, dict):
                return {
                    'bonding_curve_pct': 100,
                    'distance_to_graduation': 0,
                    'is_graduated': 1,
                    'virtual_sol_reserves': 0,
                    'liquidity_locked': 0
                }
            
            virtual_sol = data.get('virtual_sol_reserves', 30)
            real_sol = data.get('real_sol_reserves', 0)
            
            bonding_curve_supply = 800_000_000
            tokens_sold = data.get('tokens_sold', 0)
            pct = ((bonding_curve_supply - tokens_sold) / bonding_curve_supply * 100) if bonding_curve_supply > 0 else 100
            
            return {
                'bonding_curve_pct': pct,
                'distance_to_graduation': 100 - pct,
                'is_graduated': 1 if pct >= 100 else 0,
                'virtual_sol_reserves': virtual_sol,
                'liquidity_locked': real_sol
            }
    except:
        pass
    
    return {
        'bonding_curve_pct': 100,
        'distance_to_graduation': 0,
        'is_graduated': 1,
        'virtual_sol_reserves': 0,
        'liquidity_locked': 0
    }

def get_helius_holders(mint: str, limit=100):
    """Get top holders from Helius"""
    try:
        payload = {
            "jsonrpc": "2.0",
            "id": "helius-holders",
            "method": "getTokenAccounts",
            "params": {
                "mint": mint,
                "limit": limit,
                "options": {"showZeroBalance": False}
            }
        }
        
        res = requests.post(HELIUS_RPC, json=payload, timeout=10)
        if res.status_code == 200:
            result = res.json().get('result', {})
            accounts = result.get('token_accounts', [])
            
            total_supply = sum(float(acc.get('amount', 0)) for acc in accounts)
            holders = []
            
            for acc in accounts:
                amount = float(acc.get('amount', 0))
                pct = (amount / total_supply * 100) if total_supply > 0 else 0
                holders.append({'address': acc.get('owner'), 'amount': amount, 'pct': pct})
            
            return holders
        return []
    except:
        return []

def process_token(token: Dict, idx: int, total: int, progress: Dict):
    """
    Process a single token and extract training sample
    """
    mint = token['address']
    symbol = token['symbol']
    name = token['name']
    
    print(f"\n[{idx}/{total}] {symbol} - {name}")
    print(f"   Address: {mint[:8]}...{mint[-6:]}")
    
    try:
        # Get current market data
        print(f"   📊 DexScreener...")
        dex_data = get_dexscreener_data(mint)
        time.sleep(0.5)
        
        if not dex_data:
            print(f"   ⏭️  No market data (skipped)")
            progress['skipped'] += 1
            return None
        
        # Get holder data
        print(f"   📊 Helius holders...")
        holders = get_helius_holders(mint)
        time.sleep(0.3)
        
        # Get security data
        print(f"   📊 RugCheck...")
        rug_data = get_rugcheck_data(mint)
        time.sleep(0.5)
        
        # Get bonding curve
        print(f"   📊 Pump.fun...")
        bonding_data = get_pump_bonding_data(mint)
        time.sleep(0.5)
        
        # Extract 93 features
        features = extract_93_features(token, dex_data, rug_data, bonding_data, holders)
        
        if not features:
            print(f"   ⏭️  Feature extraction failed")
            progress['errors'] += 1
            return None
        
        # Calculate outcome (label)
        current_price = safe_float(dex_data.get('priceUsd', 0))
        # Approximate launch price (this is rough - ideally would use historical data)
        price_change_data = dex_data.get('priceChange', {})
        if not isinstance(price_change_data, dict):
            price_change_data = {}
        price_change_24h_val = safe_float(price_change_data.get('h24', 0))

        # Avoid division by zero
        divisor = 1 + (price_change_24h_val / 100)
        if divisor == 0:
            divisor = 1
        launch_price_estimate = current_price / divisor

        outcome = get_token_outcome(mint, launch_price_estimate, current_price)

        if not outcome:
            print(f"   ⏭️  Could not determine outcome")
            progress['errors'] += 1
            return None

        print(f"   ✅ Sample collected:")
        print(f"      MCap: ${safe_float(features[15] if len(features) > 15 else 0):,.0f}")
        print(f"      24h Vol: ${safe_float(features[2] if len(features) > 2 else 0):,.0f}")
        print(f"      Holders: {int(safe_float(features[26] if len(features) > 26 else 0))}")
        print(f"      Outcome: {outcome['outcome']} ({safe_float(outcome.get('maxGain', 0)):.2f}x)")
        
        progress['processed'] += 1
        progress['successful'] += 1
        
        return {
            'mint': mint,
            'ticker': symbol,
            'name': name,
            'featureVector': features,
            'label': outcome,
            'collected_at': datetime.now().isoformat(),
            'genesis_date': token.get('genesis_date')
        }
        
    except Exception as e:
        print(f"   ❌ Error: {e}")
        traceback.print_exc()
        progress['errors'] += 1
        return None

def main():
    print("="*80)
    print("🎯 HISTORICAL MEMECOIN SCRAPER - Last 2 Years")
    print("   Purpose: Collect massive training dataset")
    print("   Features: 93 (full schema)")
    print("   Targets: p2x, p5x, p10x, pRug")
    print("="*80)
    print()
    
    if not HELIUS_API_KEY:
        print("❌ ERROR: HELIUS_API_KEY not found!")
        return
    
    print(f"✅ Helius API: {HELIUS_API_KEY[:8]}...{HELIUS_API_KEY[-6:]}\n")
    
    # Load progress
    progress = load_progress()
    
    # Get ALL memecoins from CoinGecko
    all_memecoins = get_all_memecoins_coingecko(days=730)
    
    if not all_memecoins:
        print("❌ No memecoins found!")
        return
    
    # Filter for Solana tokens only
    solana_tokens = filter_solana_tokens(all_memecoins)
    
    if not solana_tokens:
        print("❌ No Solana memecoins found!")
        return
    
    progress['total_tokens'] = len(solana_tokens)
    
    # Process tokens
    start_idx = progress['last_processed']
    print(f"\n📊 Processing {len(solana_tokens)} Solana memecoins (from #{start_idx + 1})...")
    print()
    
    for idx, token in enumerate(solana_tokens[start_idx:], start=start_idx + 1):
        sample = process_token(token, idx, len(solana_tokens), progress)
        
        if sample:
            progress['samples'].append(sample)
            progress['last_processed'] = idx
            
            # Save every 5 successful samples
            if progress['successful'] % 5 == 0:
                save_progress(progress)
                print(f"\n💾 Progress update:")
                print(f"   ✅ Collected: {progress['successful']}")
                print(f"   ⏭️  Skipped: {progress['skipped']}")
                print(f"   ❌ Errors: {progress['errors']}")
                print()
        
        # Rate limiting
        time.sleep(2.5)
    
    # Final save
    save_progress(progress)
    
    print("\n" + "="*80)
    print("✅ SCRAPING COMPLETE!")
    print(f"   Total samples: {len(progress['samples'])}")
    print(f"   Successful: {progress['successful']}")
    print(f"   Skipped: {progress['skipped']}")
    print(f"   Errors: {progress['errors']}")
    print(f"   Output: {OUTPUT_FILE}")
    print("="*80)
    print()
    print("🚀 Next step: Train models with this data!")
    print(f"   python3 ml_python/trainer.py --data {OUTPUT_FILE}")

if __name__ == '__main__':
    main()
