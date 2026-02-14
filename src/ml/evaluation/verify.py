#!/usr/bin/env python3
"""
Solana Meme Trader - Prediction Verifier

Verifies paper trading predictions after 6+ hours by checking actual
token outcomes on DexScreener. Labels each prediction with:
  - p2x:  Did the token gain 2x or more?
  - p5x:  Did it gain 5x or more?
  - p10x: Did it gain 10x or more?
  - pRug: Did it lose 90%+ (rug pull)?

Workflow:
  1. Load unverified predictions from data/predictions/predictions.json
  2. For each 6h+ old prediction, fetch current price from DexScreener
  3. Calculate outcome (gain ratio vs entry price)
  4. Save verified results to data/predictions/results.json
  5. Add 98-feature samples to data/training/training_data.json
  6. Upgrade old 93-feature results using enriched 98-feature vectors
  7. Print accuracy summary (p2x accuracy, rug detection rate)
"""

import json
import time
import requests
from pathlib import Path
from datetime import datetime

SCRIPT_DIR = Path(__file__).resolve().parent
# SCRIPT_DIR = src/ml/evaluation/ → 3 levels up to project root
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
PREDICTIONS_FILE = PROJECT_ROOT / 'data' / 'predictions' / 'predictions.json'
RESULTS_FILE = PROJECT_ROOT / 'data' / 'predictions' / 'results.json'
TRAINING_FILE = PROJECT_ROOT / 'data' / 'training' / 'training_data.json'

DEXSCREENER_API = 'https://api.dexscreener.com/latest/dex/tokens'
SIX_HOURS_MS = 6 * 60 * 60 * 1000


def load_json(path):
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def save_json(path, data):
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)


def get_current_price(mint):
    """Get current price from DexScreener"""
    try:
        res = requests.get(f'{DEXSCREENER_API}/{mint}', timeout=10)
        if res.status_code == 200:
            data = res.json()
            pairs = data.get('pairs', [])
            if pairs:
                # Most liquid pair
                pair = max(pairs, key=lambda p: float(p.get('liquidity', {}).get('usd', 0) or 0))
                return {
                    'price': float(pair.get('priceUsd', 0) or 0),
                    'mcap': float(pair.get('marketCap', 0) or 0),
                    'volume_24h': float(pair.get('volume', {}).get('h24', 0) or 0),
                    'liquidity': float(pair.get('liquidity', {}).get('usd', 0) or 0)
                }
        return None
    except Exception as e:
        print(f"   Error fetching {mint[:8]}: {e}")
        return None


def calculate_outcome(entry_price, current_price):
    """Calculate actual outcome"""
    if not entry_price or entry_price <= 0:
        return None

    gain = current_price / entry_price

    return {
        'p2x': gain >= 2.0,
        'p5x': gain >= 5.0,
        'p10x': gain >= 10.0,
        'pRug': gain < 0.1,  # 90%+ drop = rug
        'maxGain': round(gain, 4),
        'currentGain': round(gain, 4),
        'outcome': (
            'rug' if gain < 0.1 else
            'winner_10x' if gain >= 10 else
            'winner_5x' if gain >= 5 else
            'winner_2x' if gain >= 2 else
            'neutral'
        )
    }


def main():
    print("=" * 60)
    print("PREDICTION VERIFIER")
    print("=" * 60)

    # Load predictions
    pred_data = load_json(PREDICTIONS_FILE)
    if not pred_data:
        print("No predictions file found.")
        return

    predictions = pred_data.get('predictions', [])
    print(f"Total predictions: {len(predictions)}")

    # Build lookup: mint -> prediction (with latest featureVector)
    pred_by_mint = {p['mint']: p for p in predictions}

    # Load existing results
    results_data = load_json(RESULTS_FILE) or {'results': []}
    verified_mints = {r['mint'] for r in results_data['results']}

    now_ms = int(time.time() * 1000)
    ready_to_verify = []

    for p in predictions:
        mint = p.get('mint')
        verify_at = p.get('verifyAt', 0)

        # Skip already verified (check both verified flag and verified_mints set)
        if p.get('verified', False) or mint in verified_mints:
            continue

        # Check if 6h has passed
        if now_ms >= verify_at:
            ready_to_verify.append(p)

    # Check for previously verified tokens that now have upgraded features
    upgradeable = []
    for r in results_data['results']:
        mint = r['mint']
        old_feat_count = len(r.get('featureVector', []))
        if old_feat_count < 98 and mint in pred_by_mint:
            new_feat_count = len(pred_by_mint[mint].get('featureVector', []))
            if new_feat_count == 98:
                upgradeable.append(r)

    print(f"Ready to verify (6h+ old): {len(ready_to_verify)}")
    print(f"Already verified: {len(verified_mints)}")
    print(f"Upgradeable (93→98 features): {len(upgradeable)}")
    print(f"Not ready yet: {len(predictions) - len(ready_to_verify) - len(verified_mints)}")

    if not ready_to_verify and not upgradeable:
        print("\nNothing to verify yet. Wait for predictions to age 6+ hours.")
        return

    # Verify each prediction
    new_results = []
    for i, pred in enumerate(ready_to_verify):
        mint = pred['mint']
        ticker = pred.get('ticker', '?')
        entry_price = pred.get('entryPrice', 0)

        print(f"\n[{i+1}/{len(ready_to_verify)}] {ticker} ({mint[:8]}...)")
        print(f"   Entry price: ${entry_price}")
        print(f"   ML prediction: Score={pred.get('prediction',{}).get('score',0):.1f} Grade={pred.get('prediction',{}).get('grade','?')}")

        # Get current price
        current = get_current_price(mint)
        time.sleep(0.5)  # Rate limit

        if not current:
            print(f"   No current data (token may be dead)")
            # Token dead = likely rug
            outcome = {
                'p2x': False, 'p5x': False, 'p10x': False,
                'pRug': True, 'maxGain': 0.0, 'currentGain': 0.0,
                'outcome': 'rug'
            }
        else:
            current_price = current['price']
            print(f"   Current price: ${current_price}")
            outcome = calculate_outcome(entry_price, current_price)

            if not outcome:
                print(f"   Could not calculate outcome (invalid entry price)")
                continue

        print(f"   Outcome: {outcome['outcome']} ({outcome['maxGain']:.2f}x)")

        # Compare with ML prediction
        ml_pred = pred.get('prediction', {})
        ml_correct = (
            (outcome['p2x'] and ml_pred.get('p2x', 0) > 0.5) or
            (not outcome['p2x'] and ml_pred.get('p2x', 0) <= 0.5)
        )
        print(f"   ML was {'CORRECT' if ml_correct else 'WRONG'} on p2x")

        # Build verified result
        result = {
            'mint': mint,
            'ticker': ticker,
            'name': pred.get('name', ''),
            'featureVector': pred.get('featureVector', []),
            'label': outcome,
            'prediction': ml_pred,
            'entryPrice': entry_price,
            'currentPrice': current.get('price', 0) if current else 0,
            'verifiedAt': datetime.now().isoformat(),
            'collected_at': datetime.fromtimestamp(pred.get('timestamp', 0) / 1000).isoformat() if pred.get('timestamp') else None,
            'source': 'paper_trading'
        }

        new_results.append(result)
        results_data['results'].append(result)
        
        # Mark as verified in predictions
        p['verified'] = True

    # Save results
    save_json(RESULTS_FILE, results_data)
    print(f"\nSaved {len(new_results)} new verified results")
    print(f"Total verified: {len(results_data['results'])}")
    
    # Save updated predictions with verified flags
    if new_results:
        save_json(PREDICTIONS_FILE, pred_data)
        print(f"Updated {len(new_results)} predictions with verified=True flag")

    # Add to training data
    if new_results or upgradeable:
        print("\nAdding to training data...")
        training = load_json(TRAINING_FILE) or {'samples': []}
        existing_mints = {s['mint'] for s in training['samples']}
        added = 0

        # Add newly verified results (98-feature only)
        for r in new_results:
            if r['mint'] not in existing_mints and r.get('featureVector') and len(r['featureVector']) == 98:
                training['samples'].append({
                    'mint': r['mint'],
                    'ticker': r['ticker'],
                    'name': r['name'],
                    'featureVector': r['featureVector'],
                    'label': r['label'],
                    'collected_at': r['verifiedAt'],
                    'source': 'paper_trading_verified'
                })
                existing_mints.add(r['mint'])
                added += 1

        # Upgrade old results that now have 98 features
        upgraded = 0
        for r in upgradeable:
            mint = r['mint']
            if mint not in existing_mints:
                pred = pred_by_mint[mint]
                new_fv = pred.get('featureVector', [])
                if len(new_fv) == 98:
                    # Use old verified label + new 98-feature vector
                    training['samples'].append({
                        'mint': mint,
                        'ticker': r.get('ticker', ''),
                        'name': r.get('name', ''),
                        'featureVector': new_fv,
                        'label': r['label'],
                        'collected_at': r.get('verifiedAt', ''),
                        'source': 'paper_trading_upgraded'
                    })
                    existing_mints.add(mint)
                    upgraded += 1

                    # Also update the result entry with 98-feature vector
                    r['featureVector'] = new_fv

        save_json(TRAINING_FILE, training)
        if upgraded:
            save_json(RESULTS_FILE, results_data)  # Save upgraded feature vectors
        print(f"Added {added} new + {upgraded} upgraded = {added + upgraded} samples to training data")
        print(f"Total training samples: {len(training['samples'])}")

    # Print accuracy summary
    all_results = results_data['results']
    if all_results:
        print("\n" + "=" * 60)
        print("ACCURACY SUMMARY")
        print("=" * 60)

        total = len(all_results)
        p2x_correct = sum(1 for r in all_results if
            (r['label']['p2x'] and r.get('prediction', {}).get('p2x', 0) > 0.5) or
            (not r['label']['p2x'] and r.get('prediction', {}).get('p2x', 0) <= 0.5))
        rug_correct = sum(1 for r in all_results if
            (r['label']['pRug'] and r.get('prediction', {}).get('pRug', 0) > 0.5) or
            (not r['label']['pRug'] and r.get('prediction', {}).get('pRug', 0) <= 0.5))

        winners = sum(1 for r in all_results if r['label']['p2x'])
        rugs = sum(1 for r in all_results if r['label']['pRug'])

        print(f"Total verified: {total}")
        print(f"Winners (2x+): {winners} ({winners/total*100:.1f}%)")
        print(f"Rugs: {rugs} ({rugs/total*100:.1f}%)")
        print(f"p2x accuracy: {p2x_correct/total*100:.1f}%")
        print(f"Rug accuracy: {rug_correct/total*100:.1f}%")


if __name__ == '__main__':
    main()
