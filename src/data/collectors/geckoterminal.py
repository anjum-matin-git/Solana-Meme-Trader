#!/usr/bin/env python3
"""
GeckoTerminal Solana Memecoin Scraper
Using GeckoTerminal API for massive token discovery

Advantages:
- Access to millions of tokens
- 30 calls/min (free tier)
- Real-time on-chain data
- Better Solana coverage than CoinGecko

API: https://api.geckoterminal.com/api/v2
Docs: https://www.geckoterminal.com/dex-api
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

OUTPUT_FILE = DATA_DIR / 'geckoterminal_training_data.json'
PROGRESS_FILE = DATA_DIR / 'scrape_progress_geckoterminal.json'

# API Endpoints
COINGECKO_API_KEY = os.getenv('GECKOTERMINAL_API_KEY')  # Actually CoinGecko Pro API key
COINGECKO_BASE = 'https://pro-api.coingecko.com/api/v3'  # PRO API base URL
COINGECKO_ONCHAIN = 'https://pro-api.coingecko.com/api/v3/onchain'  # New onchain endpoints
HELIUS_API_KEY = os.getenv('HELIUS_API_KEY')
HELIUS_RPC = f'https://mainnet.helius-rpc.com/?api-key={HELIUS_API_KEY}'
RUGCHECK_API = 'https://api.rugcheck.xyz/v1/tokens'
PUMP_API = 'https://frontend-api.pump.fun'

# Rate limiting - CoinGecko Pro: 500 calls/min
RATE_LIMIT_DELAY = 0.15  # 500 calls/min = ~6 calls/sec

def load_progress():
    """Load scraping progress"""
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {
        'last_page': 0,
        'samples': [],
        'total_tokens': 0,
        'processed': 0,
        'successful': 0,
        'skipped': 0,
        'errors': 0,
        'networks_scanned': [],
        'last_update': None
    }

def save_progress(data):
    """Save progress"""
    data['last_update'] = datetime.now().isoformat()
    
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(data, f, indent=2)
    
    if data['samples']:
        with open(OUTPUT_FILE, 'w') as f:
            json.dump({
                'samples': data['samples'],
                'total': len(data['samples']),
                'metadata': {
                    'collected_at': datetime.now().isoformat(),
                    'source': 'GeckoTerminal API',
                    'features': 93,
                    'networks': data['networks_scanned']
                }
            }, f, indent=2)
        print(f"   💾 Saved {len(data['samples'])} samples")

def get_solana_pools(page=1, limit=100):
    """
    Get Solana DEX pools from CoinGecko Onchain API
    Returns (pools_list, included_tokens_dict)
    """
    try:
        url = f'{COINGECKO_ONCHAIN}/networks/solana/pools'
        params = {
            'x_cg_pro_api_key': COINGECKO_API_KEY,
            'page': page,
            'include': 'base_token,quote_token,dex'
        }
        
        headers = {'accept': 'application/json'}
        
        res = requests.get(url, params=params, headers=headers, timeout=30)
        
        if res.status_code == 429:  # Rate limit
            print(f"   ⏸️  Rate limited (429), waiting 60s...")
            time.sleep(60)
            return get_solana_pools(page, limit)
        
        if res.status_code == 200:
            data = res.json()
            pools = data.get('data', [])
            
            # Build token lookup dict from included array
            tokens = {}
            for item in data.get('included', []):
                if item.get('type') == 'token':
                    tokens[item['id']] = item.get('attributes', {})
            
            return pools, tokens
        
        print(f"   ⚠️  API error: {res.status_code} - {res.text[:200]}")
        return [], {}
        
    except Exception as e:
        print(f"   ❌ Error fetching pools: {e}")
        return [], {}

def get_trending_solana_pools():
    """Get trending pools on Solana"""
    try:
        url = f'{COINGECKO_ONCHAIN}/networks/solana/trending_pools'
        params = {'x_cg_pro_api_key': COINGECKO_API_KEY}
        headers = {'accept': 'application/json'}
        
        res = requests.get(url, params=params, headers=headers, timeout=30)
        if res.status_code == 200:
            data = res.json()
            pools = data.get('data', [])
            
            tokens = {}
            for item in data.get('included', []):
                if item.get('type') == 'token':
                    tokens[item['id']] = item.get('attributes', {})
            
            return pools, tokens
        return [], {}
    except:
        return [], {}

def get_new_solana_pools():
    """Get newly created pools on Solana"""
    try:
        url = f'{COINGECKO_ONCHAIN}/networks/solana/new_pools'
        params = {'x_cg_pro_api_key': COINGECKO_API_KEY}
        headers = {'accept': 'application/json'}
        
        res = requests.get(url, params=params, headers=headers, timeout=30)
        if res.status_code == 200:
            data = res.json()
            pools = data.get('data', [])
            
            tokens = {}
            for item in data.get('included', []):
                if item.get('type') == 'token':
                    tokens[item['id']] = item.get('attributes', {})
            
            return pools, tokens
        return [], {}
    except:
        return [], {}

def extract_pool_data(pool_data: Dict, tokens_dict: Dict):
    """Extract relevant data from GeckoTerminal pool response"""
    try:
        attrs = pool_data.get('attributes', {})
        relationships = pool_data.get('relationships', {})
        
        # Get base token ID from relationships
        base_token_id = relationships.get('base_token', {}).get('data', {}).get('id')
        if not base_token_id or base_token_id not in tokens_dict:
            return None
        
        # Get token info from included tokens
        base_token = tokens_dict[base_token_id]
        token_address = base_token.get('address')
        symbol = base_token.get('symbol', 'UNKNOWN')
        
        if not token_address:
            return None
        
        return {
            'pool_address': attrs.get('address'),
            'base_token_address': token_address,  # Actual Solana mint address
            'name': attrs.get('name'),
            'symbol': symbol,
            'price_usd': float(attrs.get('base_token_price_usd') or 0),
            'price_change_24h': float(attrs.get('price_change_percentage', {}).get('h24', 0) or 0),
            'volume_24h': float(attrs.get('volume_usd', {}).get('h24', 0) or 0),
            'liquidity_usd': float(attrs.get('reserve_in_usd', 0) or 0),
            'fdv_usd': float(attrs.get('fdv_usd', 0) or 0),
            'market_cap_usd': float(attrs.get('market_cap_usd', 0) or 0),
            'pool_created_at': attrs.get('pool_created_at'),
            'transactions_h24_buys': attrs.get('transactions', {}).get('h24', {}).get('buys', 0) or 0,
            'transactions_h24_sells': attrs.get('transactions', {}).get('h24', {}).get('sells', 0) or 0,
            'dex': attrs.get('dex_id', 'unknown')
        }
    except Exception as e:
        print(f"   ⚠️  Error extracting pool data: {e}")
        return None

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

def get_rugcheck_data(mint: str):
    """Get RugCheck security analysis"""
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
            virtual_sol = data.get('virtual_sol_reserves', 30)
            real_sol = data.get('real_sol_reserves', 0)
            
            bonding_curve_supply = 800_000_000
            tokens_sold = data.get('tokens_sold', 0)
            pct = (tokens_sold / bonding_curve_supply * 100) if bonding_curve_supply > 0 else 100
            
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

def extract_93_features(pool_info: Dict, holders: List, rug_data: Dict, bonding_data: Dict) -> Optional[List]:
    """Extract all 93 features from collected data"""
    try:
        # Ensure all inputs are correct types
        if not isinstance(pool_info, dict):
            return None
        if not isinstance(holders, list):
            holders = []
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
        
        # Volume & transactions from pool
        volume_24h = pool_info.get('volume_24h', 0)
        buys_24h = pool_info.get('transactions_h24_buys', 0)
        sells_24h = pool_info.get('transactions_h24_sells', 0)
        total_txns = buys_24h + sells_24h
        
        # Market data
        mcap = pool_info.get('market_cap_usd', 0)
        fdv = pool_info.get('fdv_usd', 0)
        liquidity_usd = pool_info.get('liquidity_usd', 0)
        
        # Price data
        price_usd = pool_info.get('price_usd', 0)
        price_change_24h = pool_info.get('price_change_24h', 0)
        
        # Holders
        top10_pct = sum(h.get('pct', 0) for h in holders[:10] if isinstance(h, dict))
        whale_count = len([h for h in holders if isinstance(h, dict) and h.get('pct', 0) > 5])
        whale_risk = min(top10_pct / 40, 1.0) if top10_pct > 0 else 0
        
        # Build 93-feature vector
        features = [
            # Volume (5) - using 24h data, estimating 5m/1h
            volume_24h / 288, volume_24h / 24, volume_24h,  # Estimated 5m, 1h, 24h
            0.5, 0.5,  # volume_ratio, volume_momentum (placeholders)
            
            # Transactions (10)
            buys_24h / 288, sells_24h / 288,  # Estimated 5m buys/sells
            (buys_24h / sells_24h) if sells_24h > 0 else 1,  # buy_sell_ratio
            total_txns / 288,  # Estimated 5m total txns
            total_txns / 24,  # Estimated 1h txns
            total_txns / (24 * 60),  # txns_per_min
            1.0,  # buy_momentum
            (volume_24h / buys_24h) if buys_24h > 0 else 0,  # avg_buy_size
            0,  # bot_activity
            _rc_lp_providers(rug_data),                    # [14] LP providers

            # Market (3)
            mcap, fdv, liquidity_usd,

            # Price (8)
            price_usd, price_usd,  # price_usd, price_native
            0, 0, price_change_24h,  # 5m, 1h, 24h changes (only have 24h)
            _rc_score(rug_data),                             # [23] rugcheck score
            _rc_score_norm(rug_data),                        # [24] rugcheck score normalized
            abs(price_change_24h),  # volatility_proxy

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
            0, 0, 0, 0, 0, 0, 0,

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
            price_change_24h / 100,  # momentum
            (buys_24h / total_txns) if total_txns > 0 else 0.5,  # buy_pressure
            _rc_risk_count(rug_data),                        # [58] total risk count
            0, 0, 0,

            # Whale (3)
            _rc_has_risk(rug_data, 'High holder correlation'),  # [62] COORDINATED WALLETS
            whale_risk,
            _rc_has_risk(rug_data, 'Single holder ownership'),  # [64]

            # Meta (7)
            datetime.now().hour,
            datetime.now().weekday(),
            1 if pool_info.get('dex') == 'pump' else 0,
            1 if pool_info.get('dex') in ['raydium', 'orca'] else 0,
            0.75,
            0, 0,

            # Padding (21)
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
        ]
        
        if len(features) != 93:
            print(f"      ⚠️  Feature count mismatch: {len(features)} vs 93")
            return None
        
        return features
        
    except Exception as e:
        print(f"      ❌ Feature extraction error: {e}")
        return None

def calculate_outcome(pool_info: Dict):
    """Calculate outcome label from price change"""
    price_change_24h = pool_info.get('price_change_24h', 0)
    gain = 1.0 + (price_change_24h / 100)
    
    # Detect rug (>90% drop)
    is_rug = price_change_24h < -90
    
    return {
        'p2x': gain >= 2.0,
        'p5x': gain >= 5.0,
        'p10x': gain >= 10.0,
        'pRug': is_rug,
        'maxGain': gain,
        'currentGain': gain,
        'outcome': (
            'rug' if is_rug else
            'winner_10x' if gain >= 10 else
            'winner_5x' if gain >= 5 else
            'winner_2x' if gain >= 2 else
            'neutral'
        )
    }

def process_pool(pool_data: Dict, tokens_dict: Dict, idx: int, total: int, progress: Dict):
    """Process a single pool and extract training sample"""
    try:
        pool_info = extract_pool_data(pool_data, tokens_dict)
        
        if not pool_info:
            progress['skipped'] += 1
            return None
        
        mint = pool_info['base_token_address']
        symbol = pool_info['symbol']
        
        # Skip if no mint address
        if not mint:
            progress['skipped'] += 1
            return None
        
        print(f"\n[{idx}/{total}] {symbol}")
        print(f"   Address: {mint[:8]}...{mint[-6:]}")
        print(f"   MCap: ${pool_info['market_cap_usd']:,.0f}")
        print(f"   24h: {pool_info['price_change_24h']:+.1f}%")
        
        # Get additional data
        print(f"   📊 Helius holders...")
        holders = get_helius_holders(mint)
        time.sleep(0.3)
        
        print(f"   📊 RugCheck...")
        rug_data = get_rugcheck_data(mint)
        time.sleep(0.5)
        
        print(f"   📊 Pump.fun...")
        bonding_data = get_pump_bonding_data(mint)
        time.sleep(0.5)
        
        # Extract features
        features = extract_93_features(pool_info, holders, rug_data, bonding_data)
        
        if not features:
            progress['errors'] += 1
            return None
        
        # Calculate outcome
        outcome = calculate_outcome(pool_info)
        
        print(f"   ✅ Sample collected - Outcome: {outcome['outcome']}")
        
        progress['processed'] += 1
        progress['successful'] += 1
        
        return {
            'mint': mint,
            'ticker': symbol,
            'name': pool_info['name'],
            'featureVector': features,
            'label': outcome,
            'collected_at': datetime.now().isoformat(),
            'pool_created_at': pool_info['pool_created_at'],
            'source': 'GeckoTerminal'
        }
        
    except Exception as e:
        print(f"   ❌ Error: {e}")
        traceback.print_exc()
        progress['errors'] += 1
        return None

def main():
    print("="*80)
    print("COINGECKO ONCHAIN SOLANA SCRAPER (PRO)")
    print("Target: 20,000+ Solana memecoins")
    print("   Features: 93 (full schema)")
    print("   Rate: 500 calls/min (PRO tier with API key)")
    print("="*80)
    print()
    
    if not HELIUS_API_KEY:
        print("❌ ERROR: HELIUS_API_KEY not found!")
        return
    
    if not COINGECKO_API_KEY:
        print("❌ ERROR: COINGECKO API KEY not found!")
        return
    
    print(f"✅ Helius API: {HELIUS_API_KEY[:8]}...{HELIUS_API_KEY[-6:]}")
    print(f"✅ CoinGecko PRO: {COINGECKO_API_KEY[:8]}...{COINGECKO_API_KEY[-6:]}")
    
    print()
    
    # Load progress
    progress = load_progress()
    all_pools = []
    all_tokens = {}  # Token lookup dict: token_id -> token attributes
    
    # Get trending pools
    print("🔥 Fetching trending pools...")
    trending_pools, trending_tokens = get_trending_solana_pools()
    all_pools.extend(trending_pools)
    all_tokens.update(trending_tokens)
    print(f"   ✅ Found {len(trending_pools)} trending pools")
    time.sleep(RATE_LIMIT_DELAY)
    
    # Get new pools
    print("\n🆕 Fetching new pools...")
    new_pools, new_tokens = get_new_solana_pools()
    all_pools.extend(new_pools)
    all_tokens.update(new_tokens)
    print(f"   ✅ Found {len(new_pools)} new pools")
    time.sleep(RATE_LIMIT_DELAY)
    
    # Get paginated pools - PRO tier: unlimited pages
    # Target: 20,000 tokens = 200 pages
    print("\n📊 Fetching all pools (target: 20,000 tokens)...")
    start_page = progress['last_page'] + 1
    max_pages = 200  # 200 pages × ~100 pools = 20,000 tokens
    
    for page in range(start_page, start_page + max_pages):
        pools, tokens = get_solana_pools(page=page)
        
        if not pools:
            print(f"   ⚠️  No more pools on page {page}")
            break
        
        all_pools.extend(pools)
        all_tokens.update(tokens)
        progress['last_page'] = page
        print(f"   Page {page}: +{len(pools)} pools (total: {len(all_pools)})")
        
        time.sleep(RATE_LIMIT_DELAY)
    
    # Remove duplicates
    unique_pools = {p['id']: p for p in all_pools}.values()
    unique_pools = list(unique_pools)
    
    print(f"\n✅ Total unique pools: {len(unique_pools)}\n")
    print(f"✅ Total tokens: {len(all_tokens)}\n")
    
    progress['total_tokens'] = len(unique_pools)
    
    # Process pools
    for idx, pool in enumerate(unique_pools, start=1):
        sample = process_pool(pool, all_tokens, idx, len(unique_pools), progress)
        
        if sample:
            progress['samples'].append(sample)
            
            if progress['successful'] % 5 == 0:
                save_progress(progress)
                print(f"\n💾 Progress: {progress['successful']} successful, {progress['skipped']} skipped, {progress['errors']} errors\n")
        
        time.sleep(RATE_LIMIT_DELAY)
    
    save_progress(progress)
    
    print("\n" + "="*80)
    print("✅ SCRAPING COMPLETE!")
    print(f"   Samples: {len(progress['samples'])}")
    print(f"   Successful: {progress['successful']}")
    print(f"   Skipped: {progress['skipped']}")
    print(f"   Errors: {progress['errors']}")
    print(f"   Output: {OUTPUT_FILE}")
    print("="*80)

if __name__ == '__main__':
    main()
