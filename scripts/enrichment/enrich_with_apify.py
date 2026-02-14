#!/usr/bin/env python3
"""
ENRICH EXISTING TOKENS WITH SOCIAL FEATURES - APIFY VERSION

Adds 5 new features:
- Twitter mentions (last hour)
- Twitter engagement (avg likes/RTs/replies)
- Twitter velocity (mentions per hour)
- Developer total launches (placeholder)
- Developer success rate (placeholder)

93 existing + 5 social = 98 total features
"""

import json
import sys
import time
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.ml.features.extractor import extract_all_features

def enrich_predictions():
    """
    Add social features to all existing predictions using Apify
    """
    predictions_file = Path(__file__).parent.parent.parent / 'data' / 'predictions' / 'predictions.json'

    print("=" * 70)
    print("ENRICHING TOKENS WITH SOCIAL FEATURES (APIFY)")
    print("=" * 70)
    print()

    # Load predictions
    with open(predictions_file) as f:
        data = json.load(f)
    preds = data['predictions']

    print(f"Loaded {len(preds)} predictions")
    print(f"Adding 5 features: Twitter (3) + Dev history (2)")
    print(f"Upgrading from 93 → 98 features")
    print()

    enriched = 0
    skipped = 0
    errors = 0

    for i, pred in enumerate(preds):
        ticker = pred.get('ticker', '')
        mint = pred.get('mint', '')
        features = pred.get('featureVector', [])

        # Skip if already has 98+ features AND has valid Twitter data
        if len(features) >= 98:
            # Check if Twitter features are not all zeros (indices 93-95)
            twitter_mentions = features[93] if len(features) > 93 else 0
            twitter_engagement = features[94] if len(features) > 94 else 0
            twitter_velocity = features[95] if len(features) > 95 else 0

            # If has real Twitter data, skip
            if twitter_mentions > 0 or twitter_engagement > 0 or twitter_velocity > 0:
                skipped += 1
                continue

            # Otherwise, re-enrich (has 98 features but all zeros)
            print(f"   🔄 Re-enriching (has zeros)...")
            features = features[:93]  # Reset to 93 features to re-enrich

        # Skip if no ticker
        if not ticker or ticker == '?':
            skipped += 1
            continue

        print(f"[{i+1}/{len(preds)}] {ticker} - Extracting via Apify...")

        try:
            # Get creation timestamp for 30-min launch window analysis
            creation_time = pred.get('timestamp', None)

            # Extract all 98 features (includes Twitter in first 30 min + Dev)
            all_features = extract_all_features(mint, ticker, None, creation_time)

            if not all_features or len(all_features) < 98:
                print(f"   ⚠️  Could not extract features, skipping")
                skipped += 1
                continue

            # Get just the social features (last 5)
            social_features = all_features[93:]

            # Combine: 93 existing + 5 social = 98 total
            enriched_features = features + social_features

            # Update prediction
            pred['featureVector'] = enriched_features
            pred['featureCount'] = len(enriched_features)
            pred['enriched_with_social'] = True
            pred['enriched_via'] = 'apify'

            enriched += 1

            # Show results
            print(f"   ✅ Twitter (30min launch): {social_features[0]} mentions, {social_features[1]:.1f} engagement, {social_features[2]:.1f}/hr velocity")

            # Rate limiting - be gentle with Apify
            # Apify has usage limits but less strict than Twitter API
            if enriched % 10 == 0:
                # Save progress every 10 tokens
                with open(predictions_file, 'w') as f:
                    json.dump(data, f, indent=2)
                print(f"\n   💾 Saved progress: {enriched} enriched, {skipped} skipped, {errors} errors")
                print(f"   Cooling down: waiting 10s...")
                print()
                time.sleep(10)  # Shorter pauses than Twitter API
            else:
                time.sleep(2)  # Small delay between requests

        except Exception as e:
            print(f"   ❌ Error: {e}")
            errors += 1
            time.sleep(5)  # Wait a bit on errors

    # Save enriched predictions
    with open(predictions_file, 'w') as f:
        json.dump(data, f, indent=2)

    print()
    print("=" * 70)
    print("ENRICHMENT COMPLETE")
    print("=" * 70)
    print(f"Total predictions: {len(preds)}")
    print(f"Enriched: {enriched}")
    print(f"Skipped: {skipped}")
    print(f"Errors: {errors}")
    print()
    print(f"Saved to: {predictions_file}")
    print()

def main():
    print()
    print("🚀 APIFY-POWERED SOCIAL ENRICHMENT")
    print()
    print("This will:")
    print("  1. Add 5 social features to all existing predictions")
    print("     - Twitter mentions, engagement, velocity (3)")
    print("     - Developer history (2)")
    print("  2. Use Apify Twitter scraper (cheaper than Twitter API)")
    print("  3. Upgrade from 93 → 98 features")
    print()
    print("💰 Cost: $0.25-0.50 per 1,000 tweets")
    print("   Estimated: ~$20-40 for all 4,211 tokens")
    print()
    print("⏱️  Estimated time: ~36 hours")
    print()
    print("Starting enrichment automatically...")
    print()

    # Enrich predictions
    enrich_predictions()

    print()
    print("=" * 70)
    print("ENRICHMENT COMPLETE")
    print("=" * 70)
    print()
    print("Next step: Retrain models with 98 features")
    print("Run: node ml/train_advanced.js")

if __name__ == "__main__":
    main()
