#!/usr/bin/env python3
"""
ENRICH EXISTING TOKENS WITH DEVELOPER HISTORY FEATURES

Adds/updates 2 features (97 & 98) for tokens that already have 98 features
but with placeholder zeros for dev history:
  - Feature 97: Developer total launches (via Helius DAS API)
  - Feature 98: Developer success rate (sampled via DexScreener)

This script runs independently from the Twitter enrichment (enrich_with_apify.py).
It processes tokens that already have 98 features (Twitter done) but dev history = 0.

APIs used: RugCheck (creator wallet), Helius DAS (launch history), DexScreener (success check)
No Apify calls needed - much faster than Twitter enrichment.
"""

import json
import sys
import time
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.ml.features.extractor import get_creator_wallet, get_developer_history, get_rugcheck_data


def enrich_dev_history():
    """
    Add developer history features to predictions that have 98 features
    but zero values for dev history (features 97 & 98).
    """
    predictions_file = project_root / 'data' / 'predictions' / 'predictions.json'

    print("=" * 70)
    print("ENRICHING TOKENS WITH DEVELOPER HISTORY (Features 97 & 98)")
    print("=" * 70)
    print()

    # Load predictions
    with open(predictions_file) as f:
        data = json.load(f)
    preds = data['predictions']

    total = len(preds)
    needs_enrichment = 0
    already_done = 0
    not_ready = 0

    # Count what needs work
    for pred in preds:
        features = pred.get('featureVector', [])
        if len(features) >= 98:
            dev_launches = features[96]  # index 96 = Feature 97
            dev_success = features[97]   # index 97 = Feature 98
            if dev_launches == 0 and dev_success == 0.0:
                needs_enrichment += 1
            else:
                already_done += 1
        else:
            not_ready += 1  # Still waiting for Twitter enrichment

    print(f"Total predictions:     {total}")
    print(f"Need dev enrichment:   {needs_enrichment}")
    print(f"Already enriched:      {already_done}")
    print(f"Not ready (< 98 feat): {not_ready}")
    print()

    if needs_enrichment == 0:
        print("Nothing to enrich! All tokens either have dev history or aren't ready yet.")
        return

    print(f"Starting enrichment of {needs_enrichment} tokens...")
    print(f"APIs: RugCheck → Helius DAS → DexScreener (sampled)")
    print(f"Estimated time per token: ~5-8 seconds")
    print(f"Estimated total: ~{needs_enrichment * 7 // 60} minutes")
    print()

    enriched = 0
    skipped = 0
    errors = 0

    for i, pred in enumerate(preds):
        features = pred.get('featureVector', [])
        ticker = pred.get('ticker', '?')
        mint = pred.get('mint', '')

        # Skip tokens not ready for dev enrichment
        if len(features) < 98:
            continue

        # Skip tokens already enriched with dev history
        dev_launches = features[96]
        dev_success = features[97]
        if dev_launches != 0 or dev_success != 0.0:
            continue

        print(f"[{enriched + 1}/{needs_enrichment}] {ticker} ({mint[:16]}...)")

        try:
            # Step 1: Get creator wallet from RugCheck
            creator_wallet = get_creator_wallet(mint)

            if not creator_wallet:
                print(f"   ⚠️  No creator wallet found, keeping zeros")
                skipped += 1
                continue

            # Step 2: Get developer history from Helius DAS API
            dev_history = get_developer_history(creator_wallet)

            # Step 3: Update features 97 & 98
            features[96] = dev_history['launches']
            features[97] = dev_history['success_rate']
            pred['featureVector'] = features
            pred['enriched_dev_history'] = True

            enriched += 1
            print(f"   ✅ Launches: {dev_history['launches']}, Success: {dev_history['success_rate']:.2%}")

            # Save progress every 10 tokens
            if enriched % 10 == 0:
                with open(predictions_file, 'w') as f:
                    json.dump(data, f, indent=2)
                print(f"\n   💾 Saved progress: {enriched} enriched, {skipped} skipped, {errors} errors\n")

            # Rate limiting
            time.sleep(1)

        except Exception as e:
            print(f"   ❌ Error: {e}")
            errors += 1
            time.sleep(3)

    # Final save
    with open(predictions_file, 'w') as f:
        json.dump(data, f, indent=2)

    print()
    print("=" * 70)
    print("DEV HISTORY ENRICHMENT COMPLETE")
    print("=" * 70)
    print(f"Processed:  {enriched + skipped + errors}")
    print(f"Enriched:   {enriched}")
    print(f"Skipped:    {skipped}")
    print(f"Errors:     {errors}")
    print(f"Saved to:   {predictions_file}")
    print()


def main():
    print()
    print("🔧 DEVELOPER HISTORY ENRICHMENT (Features 97 & 98)")
    print()
    print("This will:")
    print("  1. Get creator wallet from RugCheck")
    print("  2. Query Helius DAS API for all tokens by that creator")
    print("  3. Sample up to 10 tokens via DexScreener for success rate")
    print("  4. Update Feature 97 (launches) and Feature 98 (success rate)")
    print()
    print("No Apify calls needed - much faster than Twitter enrichment!")
    print()
    print("Starting...")
    print()

    enrich_dev_history()

    print()
    print("Done! Verify with:")
    print('  jq \'[.predictions[] | select(.featureVector[96] > 0)] | length\' data/predictions/predictions.json')


if __name__ == "__main__":
    main()
