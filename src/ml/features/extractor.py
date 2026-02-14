#!/usr/bin/env python3
"""
Solana Meme Trader - Feature Extractor

Extracts a 98-dimensional feature vector for any Solana token.
Features are organized into 4 categories:

  Base Features (93):
    [0-2]   Volume metrics (5m, 1h, 24h)
    [3-4]   Volume ratios and momentum
    [5-14]  Transaction counts and buy/sell analysis
    [15-19] Market data (mcap, FDV, liquidity, prices)
    [20-25] Price changes, volatility, rug risk scores
    [26-34] Holder distribution and concentration
    [35-53] Security flags (mint authority, freeze, LP status)
    [54-66] Advanced on-chain metrics (age, txn patterns)
    [67-92] Token metadata and risk indicators

  Social Features (3) - via Apify Twitter scraper:
    [93] Twitter mentions in first 30 minutes
    [94] Average engagement (likes + RTs + replies)
    [95] Mention velocity (mentions per hour)

  Developer History Features (2) - via Helius DAS API:
    [96] Total token launches by creator wallet
    [97] Historical success rate (mcap > $200K AND vol24h > $10K)

Data Sources:
  - DexScreener API: Market data, pricing, volume
  - RugCheck API: Security analysis, creator wallet
  - Pump.fun API: Bonding curve status
  - Helius RPC: Holder data, on-chain metrics
  - Helius DAS API: Developer launch history
  - Apify (Tweet Scraper): Twitter social signals

Usage:
  python3 src/ml/features/extractor.py <MINT_ADDRESS>
"""

import sys
import json
import warnings
warnings.filterwarnings("ignore")
import requests
import time
import os
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

# Load environment variables
try:
    from dotenv import load_dotenv
    # Go up to project root: extractor.py -> features/ -> ml/ -> src/ -> root/
    env_path = Path(__file__).parent.parent.parent.parent / '.env'
    load_dotenv(env_path)
except ImportError:
    # Manually load .env if dotenv not available
    env_path = Path(__file__).parent.parent.parent.parent / '.env'
    if env_path.exists():
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    os.environ[key.strip()] = value.strip()

# API endpoints
DEXSCREENER_API = 'https://api.dexscreener.com/latest/dex'
RUGCHECK_API = 'https://api.rugcheck.xyz/v1'
PUMPFUN_API = 'https://frontend-api.pump.fun'
HELIUS_API_KEY = os.getenv('HELIUS_API_KEY', '')
HELIUS_RPC = f'https://mainnet.helius-rpc.com/?api-key={HELIUS_API_KEY}'
APIFY_API_TOKEN = os.getenv('APIFY_API_TOKEN', '')

# Initialize Apify client
if APIFY_API_TOKEN:
    try:
        from apify_client import ApifyClient
        apify_client = ApifyClient(APIFY_API_TOKEN)
    except ImportError:
        apify_client = None
else:
    apify_client = None

# ===================================================================
# BASE FEATURES (93 features)
# ===================================================================

def get_dexscreener_data(mint: str):
    try:
        res = requests.get(f'{DEXSCREENER_API}/tokens/{mint}', timeout=10)
        if res.status_code == 200:
            data = res.json()
            pairs = data.get('pairs', [])
            if pairs:
                return max(pairs, key=lambda p: float(p.get('liquidity', {}).get('usd', 0) or 0))
        return None
    except:
        return None

def get_rugcheck_data(mint: str):
    try:
        res = requests.get(f'{RUGCHECK_API}/tokens/{mint}/report', timeout=10)
        if res.status_code == 200:
            return res.json()
        return {}
    except:
        return {}

def parse_rugcheck_features(rug_data: dict) -> dict:
    """Extract all useful features from RugCheck response"""
    if not rug_data or not isinstance(rug_data, dict):
        return {
            'creator_pct': 0, 'insiders_detected': 0, 'insider_networks': 0,
            'has_mint_authority': 0, 'has_freeze_authority': 0,
            'lp_unlocked': 0, 'mutable_metadata': 0,
            'rugcheck_score': 0, 'rugcheck_score_norm': 0,
            'high_holder_correlation': 0, 'single_holder_ownership': 0,
            'total_risk_count': 0, 'top10_high_ownership': 0,
            'total_lp_providers': 0, 'is_rugged': 0,
        }

    # Creator holding %
    creator = rug_data.get('creator')
    creator_pct = creator.get('percentOwned', 0) if isinstance(creator, dict) else 0

    # Bundle / insider detection
    insiders_detected = rug_data.get('graphInsidersDetected', 0) or 0
    insider_networks_raw = rug_data.get('insiderNetworks')
    insider_networks = len(insider_networks_raw) if isinstance(insider_networks_raw, list) else 0

    # Risk flags
    risks = rug_data.get('risks') or []
    risk_names = set()
    if isinstance(risks, list):
        risk_names = {r.get('name', '') for r in risks if isinstance(r, dict)}

    has_mint_authority = 1 if 'Mint Authority still enabled' in risk_names else 0
    has_freeze_authority = 1 if 'Freeze Authority still enabled' in risk_names else 0
    lp_unlocked = 1 if 'Large Amount of LP Unlocked' in risk_names else 0
    mutable_metadata = 1 if 'Mutable metadata' in risk_names else 0
    high_holder_correlation = 1 if 'High holder correlation' in risk_names else 0
    single_holder_ownership = 1 if 'Single holder ownership' in risk_names else 0
    top10_high_ownership = 1 if 'Top 10 holders high ownership' in risk_names else 0

    # RugCheck score (higher = riskier)
    rugcheck_score = float(rug_data.get('score', 0) or 0)
    rugcheck_score_norm = min(rugcheck_score / 50000.0, 1.0)

    # Other fields
    total_risk_count = len(risk_names)
    total_lp_providers = int(rug_data.get('totalLPProviders', 0) or 0)
    is_rugged = 1 if rug_data.get('rugged') else 0

    return {
        'creator_pct': creator_pct,
        'insiders_detected': insiders_detected,
        'insider_networks': insider_networks,
        'has_mint_authority': has_mint_authority,
        'has_freeze_authority': has_freeze_authority,
        'lp_unlocked': lp_unlocked,
        'mutable_metadata': mutable_metadata,
        'rugcheck_score': rugcheck_score,
        'rugcheck_score_norm': rugcheck_score_norm,
        'high_holder_correlation': high_holder_correlation,
        'single_holder_ownership': single_holder_ownership,
        'total_risk_count': total_risk_count,
        'top10_high_ownership': top10_high_ownership,
        'total_lp_providers': total_lp_providers,
        'is_rugged': is_rugged,
    }

def get_pumpfun_data(mint: str):
    try:
        res = requests.get(f'{PUMPFUN_API}/coins/{mint}', timeout=10)
        if res.status_code == 200:
            data = res.json()
            if data:
                bonding_pct = (data.get('virtual_sol_reserves', 0) / 85.0) * 100 if data.get('virtual_sol_reserves') else 100
                return {
                    'bonding_curve_pct': min(100, bonding_pct),
                    'distance_to_graduation': max(0, 100 - bonding_pct),
                    'is_graduated': 1 if bonding_pct >= 100 else 0,
                    'virtual_sol_reserves': data.get('virtual_sol_reserves', 0),
                    'liquidity_locked': 0
                }
        return {'bonding_curve_pct': 100, 'distance_to_graduation': 0, 'is_graduated': 1, 'virtual_sol_reserves': 0, 'liquidity_locked': 0}
    except:
        return {'bonding_curve_pct': 100, 'distance_to_graduation': 0, 'is_graduated': 1, 'virtual_sol_reserves': 0, 'liquidity_locked': 0}

def get_holders(mint: str):
    try:
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "getTokenAccounts",
            "params": {
                "mint": mint,
                "limit": 100
            }
        }
        res = requests.post(HELIUS_RPC, json=payload, timeout=10)
        if res.status_code == 200:
            result = res.json().get('result', {})
            token_accounts = result.get('token_accounts', [])
            total_supply = sum(float(acc.get('amount', 0)) for acc in token_accounts)

            holders = []
            for acc in token_accounts:
                amount = float(acc.get('amount', 0))
                pct = (amount / total_supply * 100) if total_supply > 0 else 0
                holders.append({'pct': pct, 'amount': amount})

            return sorted(holders, key=lambda h: h['pct'], reverse=True)
        return []
    except:
        return []

# ===================================================================
# SOCIAL FEATURES (5 features)
# ===================================================================

def get_twitter_mentions_apify(mint, ticker, creation_time=None, hours=0.5):
    """
    Get Twitter mentions using Apify scraper.

    Args:
        mint: Token contract address
        ticker: Token ticker symbol
        creation_time: Token creation timestamp (ms). If provided, searches tweets from launch to launch+hours.
        hours: Time window in hours. If creation_time provided, searches first N hours after launch (default: 0.5 = 30 min).
               If no creation_time, searches last N hours from now.

    Returns:
        dict with mentions, engagement, velocity
    """
    if not apify_client:
        return {'mentions': 0, 'engagement': 0, 'velocity': 0}

    try:
        # Determine time window for filtering results
        if creation_time:
            # Filter tweets in first N hours after token creation
            creation_dt = datetime.fromtimestamp(creation_time / 1000, tz=timezone.utc)
            cutoff_start = creation_dt
            cutoff_end = creation_dt + timedelta(hours=hours)
            time_window = hours
        else:
            # Filter last N hours from now (fallback)
            cutoff_start = datetime.now(timezone.utc) - timedelta(hours=hours)
            cutoff_end = datetime.now(timezone.utc)
            time_window = hours

        # Build search query with time filters
        # Search by both contract address AND ticker for better coverage
        if creation_time:
            # Twitter API only accepts date format (YYYY-MM-DD), not datetime
            since_date = cutoff_start.strftime('%Y-%m-%d')
            until_date = cutoff_end.strftime('%Y-%m-%d')
            search_query = f'"{mint}" OR ${ticker} since:{since_date} until:{until_date}'
        else:
            # Just search by contract address and ticker
            search_query = f'"{mint}" OR ${ticker}'

        run_input = {
            "searchTerms": [search_query],
            "maxItems": 100,
            "sort": "Latest",
            "includeSearchTerms": True,
            "customMapFunction": "(object) => { return { ...object } }",
        }

        # Use the actor that works with these parameters
        run = apify_client.actor("apidojo/tweet-scraper").call(run_input=run_input)

        tweets = []
        for item in apify_client.dataset(run["defaultDatasetId"]).iterate_items():
            tweets.append(item)

        # Filter to time window
        recent_tweets = []
        total_engagement = 0

        for tweet in tweets:
            created_at = tweet.get('createdAt', '')
            if created_at:
                try:
                    tweet_time = datetime.strptime(created_at, "%a %b %d %H:%M:%S %z %Y")
                    # Check if tweet is within the target time window
                    if cutoff_start <= tweet_time <= cutoff_end:
                        recent_tweets.append(tweet)
                        likes = tweet.get('likeCount', 0) or 0
                        retweets = tweet.get('retweetCount', 0) or 0
                        replies = tweet.get('replyCount', 0) or 0
                        quotes = tweet.get('quoteCount', 0) or 0
                        bookmarks = tweet.get('bookmarkCount', 0) or 0
                        # Weight: likes(1x) + retweets(2x) + replies(3x) + quotes(2x) + bookmarks(1x)
                        total_engagement += likes + (retweets * 2) + (replies * 3) + (quotes * 2) + bookmarks
                except:
                    pass  # Skip tweets with invalid dates

        mentions = len(recent_tweets)
        avg_engagement = total_engagement / mentions if mentions > 0 else 0
        velocity = mentions / time_window if time_window > 0 else 0

        return {
            'mentions': mentions,
            'engagement': avg_engagement,
            'velocity': velocity
        }
    except Exception as e:
        return {'mentions': 0, 'engagement': 0, 'velocity': 0}

# Cache developer history to avoid redundant API calls
_dev_history_cache = {}

def get_creator_wallet(mint: str, rug_data: dict = None) -> str:
    """
    Get creator wallet address for a token.
    First tries existing rug_data, then fetches from RugCheck if needed.
    """
    # Try from rug_data if already fetched
    if rug_data:
        creator = rug_data.get('creator', '')
        if isinstance(creator, dict):
            return creator.get('address', '')
        return str(creator) if creator else ''

    # Fetch from RugCheck
    try:
        res = requests.get(f'{RUGCHECK_API}/tokens/{mint}/report', timeout=10)
        if res.status_code == 200:
            data = res.json()
            creator = data.get('creator', '')
            if isinstance(creator, dict):
                return creator.get('address', '')
            return str(creator) if creator else ''
    except:
        pass
    return ''


def get_developer_history(creator_wallet):
    """
    Check developer's token launch history using two complementary Helius APIs:

    1. Helius DAS API (getAssetsByCreator) - finds tokens where wallet is metadata creator
    2. Helius Parsed Transactions API - finds pump.fun CREATE transactions by the wallet

    Takes the higher count from either method. Then samples up to 10 tokens via
    DexScreener to estimate success rate. A token is "successful" if it has
    market cap > $1,000 or 24h volume > $100.

    Returns:
        dict with 'launches' (int) and 'success_rate' (float 0.0-1.0)
    """
    if not creator_wallet:
        return {'launches': 0, 'success_rate': 0.0}

    # Check cache first
    if creator_wallet in _dev_history_cache:
        return _dev_history_cache[creator_wallet]

    fungible_tokens = []

    # Method 1: Helius DAS API (getAssetsByCreator)
    try:
        payload = {
            'jsonrpc': '2.0',
            'id': 1,
            'method': 'getAssetsByCreator',
            'params': {
                'creatorAddress': creator_wallet,
                'onlyVerified': False,
                'page': 1,
                'limit': 1000,
            }
        }
        res = requests.post(HELIUS_RPC, json=payload, timeout=15)
        if res.status_code == 200:
            data = res.json()
            if 'error' not in data:
                items = data.get('result', {}).get('items', [])
                for item in items:
                    token_id = item.get('id', '')
                    interface = item.get('interface', '')
                    if 'pump' in token_id or interface in ('FungibleToken', 'FungibleAsset'):
                        if token_id not in fungible_tokens:
                            fungible_tokens.append(token_id)
    except:
        pass

    # Method 2: Helius Parsed Transactions API (pump.fun CREATE events)
    try:
        api_key = HELIUS_RPC.split('api-key=')[-1] if 'api-key=' in HELIUS_RPC else ''
        if api_key:
            url = f'https://api.helius.xyz/v0/addresses/{creator_wallet}/transactions?api-key={api_key}&limit=100&type=CREATE'
            res = requests.get(url, timeout=15)
            if res.status_code == 200:
                txs = res.json()
                for tx in txs:
                    if tx.get('source') == 'PUMP_FUN' and tx.get('type') == 'CREATE':
                        # Extract mint from token transfers if available
                        for transfer in tx.get('tokenTransfers', []):
                            mint_addr = transfer.get('mint', '')
                            if mint_addr and mint_addr not in fungible_tokens:
                                fungible_tokens.append(mint_addr)
    except:
        pass

    launches = len(fungible_tokens)

    if launches == 0:
        result = {'launches': 0, 'success_rate': 0.0}
        _dev_history_cache[creator_wallet] = result
        return result

    # Sample up to 10 tokens to estimate success rate via DexScreener
    sample_size = min(10, launches)
    sample = fungible_tokens[:sample_size]
    successful = 0
    checked = 0

    for mint_addr in sample:
        try:
            dex_res = requests.get(f'{DEXSCREENER_API}/tokens/{mint_addr}', timeout=8)
            if dex_res.status_code == 200:
                pairs = dex_res.json().get('pairs', [])
                if pairs:
                    pair = pairs[0]
                    mcap = float(pair.get('marketCap', 0) or 0)
                    vol24 = float(pair.get('volume', {}).get('h24', 0) or 0)
                    # "Successful" = market cap > $200K and meaningful volume > $10K
                    if mcap > 200000 and vol24 > 10000:
                        successful += 1
            checked += 1
            time.sleep(0.3)  # Be gentle with DexScreener
        except:
            checked += 1

    success_rate = successful / checked if checked > 0 else 0.0

    result = {'launches': launches, 'success_rate': success_rate}
    _dev_history_cache[creator_wallet] = result
    return result

# ===================================================================
# MAIN EXTRACTION FUNCTION
# ===================================================================

def extract_all_features(mint: str, ticker: str = None, creator_wallet: str = None, creation_time: int = None) -> Optional[List]:
    """
    Extract all 98 features for a token

    Args:
        mint: Token mint address
        ticker: Token ticker symbol
        creator_wallet: Creator wallet address
        creation_time: Token creation timestamp in milliseconds (for 15-min launch window analysis)

    Returns:
    - 93 base features (market data, holders, risk)
    - 5 social features (Twitter in first 30 min after creation, dev history)
    - Total: 98 features
    """

    # Fetch base data
    dex_data = get_dexscreener_data(mint)
    if not dex_data:
        return None

    time.sleep(0.5)
    rug_data = get_rugcheck_data(mint)
    rug = parse_rugcheck_features(rug_data)

    time.sleep(0.5)
    bonding_data = get_pumpfun_data(mint)

    time.sleep(0.5)
    holders = get_holders(mint)

    # Extract base 93 features
    pair = dex_data
    m5 = pair.get('txns', {}).get('m5', {}) or {'buys': 0, 'sells': 0}
    h1 = pair.get('txns', {}).get('h1', {}) or {'buys': 0, 'sells': 0}

    # Volume
    volume_5m = float(pair.get('volume', {}).get('m5', 0) or 0)
    volume_1h = float(pair.get('volume', {}).get('h1', 0) or 0)
    volume_24h = float(pair.get('volume', {}).get('h24', 0) or 0)

    # Transactions
    buy_count = m5.get('buys', 0) or 0
    sell_count = m5.get('sells', 0) or 0
    total_txns = buy_count + sell_count

    # Market
    mcap = float(pair.get('marketCap', 0) or 0)
    fdv = float(pair.get('fdv', 0) or 0)
    liquidity_usd = float(pair.get('liquidity', {}).get('usd', 0) or 0)

    # Price
    price_usd = float(pair.get('priceUsd', 0) or 0)
    price_native = float(pair.get('priceNative', 0) or 0)
    price_change_5m = float(pair.get('priceChange', {}).get('m5', 0) or 0)
    price_change_1h = float(pair.get('priceChange', {}).get('h1', 0) or 0)
    price_change_24h = float(pair.get('priceChange', {}).get('h24', 0) or 0)

    # Holders
    top10_pct = sum(h.get('pct', 0) for h in holders[:10])
    whale_count = len([h for h in holders if h.get('pct', 0) > 5])
    whale_risk = min(top10_pct / 40, 1.0) if top10_pct > 0 else 0

    # Build 93-feature vector
    base_features = [
        # Volume (5) [0-4]
        volume_5m, volume_1h, volume_24h,
        (volume_5m / volume_1h * 12) if volume_1h > 0 else 0,
        (volume_1h / volume_24h * 24) if volume_24h > 0 else 0,

        # Transactions (10) [5-14]
        buy_count, sell_count,
        (buy_count / sell_count) if sell_count > 0 else 1,
        total_txns,
        (h1.get('buys', 0) + h1.get('sells', 0)),
        total_txns / 5 if total_txns > 0 else 0,
        1.0,
        (volume_5m / buy_count) if buy_count > 0 else 0,
        1 if (total_txns / 5 > 20 and buy_count > sell_count * 5) else 0,
        rug['total_lp_providers'],

        # Market (3) [15-17]
        mcap, fdv, liquidity_usd,

        # Price (8) [18-25]
        price_usd, price_native,
        price_change_5m, price_change_1h, price_change_24h,
        rug['rugcheck_score'],
        rug['rugcheck_score_norm'],
        abs(price_change_1h),

        # Holders (7) [26-32]
        len(holders), top10_pct, whale_count,
        rug['creator_pct'],
        rug['insiders_detected'],
        whale_risk,
        rug['insider_networks'],

        # Liquidity (3) [33-35]
        (liquidity_usd / mcap) if mcap > 0 else 0,
        (volume_24h / liquidity_usd) if liquidity_usd > 0 else 0,
        bonding_data.get('liquidity_locked', 0),

        # Bonding Curve (4) [36-39]
        bonding_data.get('bonding_curve_pct', 100),
        bonding_data.get('distance_to_graduation', 0),
        bonding_data.get('is_graduated', 1),
        bonding_data.get('virtual_sol_reserves', 0),

        # Social (9) [40-48]
        rug['is_rugged'],
        rug['top10_high_ownership'],
        0, 0, 0, 0,
        1 if pair.get('info', {}).get('websites') else 0,
        1 if any(s.get('type') == 'twitter' for s in pair.get('info', {}).get('socials', [])) else 0,
        1 if any(s.get('type') == 'telegram' for s in pair.get('info', {}).get('socials', [])) else 0,

        # Sentiment (2) [49-50]
        0.5, 0,

        # Contract (4) [51-54]
        rug['has_mint_authority'],
        rug['has_freeze_authority'],
        rug['lp_unlocked'],
        rug['mutable_metadata'],

        # Age (1) [55]
        0,

        # Technical (6) [56-61]
        price_change_1h / 100 if price_change_1h else 0,
        (buy_count / total_txns) if total_txns > 0 else 0.5,
        rug['total_risk_count'],
        0, 0, 0,

        # Whale behavior (3) [62-64]
        rug['high_holder_correlation'],
        whale_risk,
        rug['single_holder_ownership'],

        # Meta (7) [65-71]
        datetime.now().hour,
        datetime.now().weekday(),
        1 if bonding_data.get('bonding_curve_pct', 100) < 100 else 0,
        1 if bonding_data.get('bonding_curve_pct', 100) >= 100 else 0,
        0.85,
        0,
        0,

        # Padding (21) [72-92]
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    ]

    # Extract social features (5 features)
    # Get ticker from DexScreener if not provided
    if not ticker:
        ticker = pair.get('baseToken', {}).get('symbol', 'UNKNOWN')

    # Get Twitter data from first 30 minutes after token creation (if creation_time provided)
    twitter = get_twitter_mentions_apify(mint, ticker, creation_time=creation_time)

    # Get developer history - use creator wallet from RugCheck data (already fetched above)
    if not creator_wallet:
        creator_wallet = get_creator_wallet(mint, rug_data=rug_data)
    dev_history = get_developer_history(creator_wallet)

    social_features = [
        twitter['mentions'],          # Feature 94: Twitter mentions (1h)
        twitter['engagement'],         # Feature 95: Avg engagement per tweet
        twitter['velocity'],           # Feature 96: Mentions per hour
        dev_history['launches'],       # Feature 97: Dev total launches
        dev_history['success_rate'],   # Feature 98: Dev success rate
    ]

    # Combine all 98 features
    all_features = base_features + social_features

    return all_features

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(json.dumps({"error": "Missing mint address"}))
        sys.stderr.write("Usage: python3 extract_features.py <MINT_ADDRESS> [CREATION_TIME]\n")
        sys.exit(1)

    mint = sys.argv[1]
    creation_time = int(sys.argv[2]) if len(sys.argv) > 2 else None

    sys.stderr.write(f"Extracting 98 features for {mint}...\n")
    sys.stderr.flush()
    features = extract_all_features(mint, creation_time=creation_time)

    if features:
        print(json.dumps({
            "success": True,
            "mint": mint,
            "features": features,
            "feature_count": len(features)
        }, indent=2))
    else:
        print(json.dumps({
            "success": False,
            "error": "Could not fetch token data"
        }))
        sys.exit(1)
