# Solana Meme Trader

**ML-powered Solana memecoin trading system** with real-time token discovery, 98-feature extraction, and calibrated XGBoost prediction models.

## Overview

Solana Meme Trader discovers newly launched Solana memecoins in real-time, extracts 98 engineered features per token, and predicts outcomes using 4 calibrated XGBoost classifiers. The system operates in paper trading mode, building a verified training dataset from live market observations.

### Key Capabilities

- **Real-time token discovery** via Helius WebSocket + DexScreener APIs
- **98-feature extraction** spanning market, on-chain, social, and developer metrics
- **4 XGBoost models** predicting 2x, 5x, 10x gains and rug pulls
- **Platt-calibrated probabilities** — predicted probabilities match actual frequencies
- **Automated verification** — outcomes checked after 6 hours, feeding back into training

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    TOKEN DISCOVERY                          │
│  Helius WebSocket ──┐                                       │
│  DexScreener Poll ──┼──> Processing Queue ──> Feature       │
│  (profiles/boosts)  │                        Extraction     │
│  DexScreener Search ┘                        (98 features)  │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                    ML PREDICTION                            │
│  predictor.py                                               │
│  ┌──────────┐   ┌──────────┐   ┌──────────────┐            │
│  │ Preprocess│──>│ XGBoost  │──>│  Calibrated  │──> Score   │
│  │ (log,clip │   │ (4 models│   │ Probabilities│   (0-100)  │
│  │  scale)   │   │  p2x/5x/ │   │ + Grade A-F  │            │
│  └──────────┘   │  10x/rug)│   └──────────────┘            │
│                  └──────────┘                                │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                    VERIFICATION LOOP                        │
│  After 6h: check DexScreener ──> label outcome ──> add to  │
│  training data ──> retrain models periodically              │
└─────────────────────────────────────────────────────────────┘
```

## Feature Pipeline (98 dimensions)

| Range | Category | Count | Source |
|-------|----------|-------|--------|
| 0-2 | Volume (5m, 1h, 24h) | 3 | DexScreener |
| 3-4 | Volume ratios & momentum | 2 | Computed |
| 5-14 | Transaction counts, buy/sell | 10 | DexScreener |
| 15-19 | Market data (mcap, FDV, liq, price) | 5 | DexScreener |
| 20-25 | Price changes, volatility, risk | 6 | DexScreener + RugCheck |
| 26-34 | Holder distribution & concentration | 9 | Helius RPC |
| 35-53 | Security flags (mint auth, freeze, LP) | 19 | RugCheck |
| 54-66 | On-chain metrics (age, txn patterns) | 13 | Helius + Pump.fun |
| 67-92 | Token metadata & risk indicators | 26 | Multi-source |
| 93-95 | **Twitter social** (mentions, engagement, velocity) | 3 | Apify |
| 96-97 | **Developer history** (launches, success rate) | 2 | Helius DAS |

## Project Structure

```
solana-meme-trader/
├── src/
│   ├── core/
│   │   ├── paper_trader.js      # Main entry: real-time token discovery + ML
│   │   └── config.js            # System configuration (env-based)
│   ├── ml/
│   │   ├── features/
│   │   │   └── extractor.py     # 98-feature extraction engine
│   │   ├── inference/
│   │   │   └── predictor.py     # ML prediction (stdin/stdout JSON)
│   │   ├── training/
│   │   │   ├── trainer.py       # XGBoost model training pipeline
│   │   │   └── normalizer.py    # Feature normalization utilities
│   │   └── evaluation/
│   │       └── verify.py        # Outcome verification + training data gen
│   └── data/
│       └── collectors/
│           ├── geckoterminal.py  # Historical data from CoinGecko/GeckoTerminal
│           └── historical.py    # 2-year historical memecoin scraper
├── scripts/
│   └── enrichment/
│       ├── enrich_with_apify.py     # Batch Twitter feature enrichment
│       └── enrich_dev_history.py    # Batch developer history enrichment
├── data/                        # (gitignored - runtime data)
│   ├── predictions/             # Live predictions + verified results
│   ├── training/                # Training dataset (verified samples)
│   ├── models/                  # Trained model artifacts (.pkl)
│   └── coingecko/               # Historical scrape data
├── docs/                        # Additional documentation
├── .env.example                 # Required environment variables
├── package.json                 # Node.js dependencies
└── requirements.txt             # Python dependencies
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Token Discovery | Node.js, WebSocket, DexScreener API |
| Feature Extraction | Python, Helius RPC/DAS, RugCheck, Pump.fun |
| ML Models | XGBoost + scikit-learn (Platt calibration, RobustScaler) |
| Social Data | Apify Tweet Scraper |
| Developer Analysis | Helius DAS + Parsed Transactions API |
| Data Format | JSON (feature vectors, predictions, training samples) |

## Quick Start

### Prerequisites

- Node.js 18+
- Python 3.9+
- API keys: Helius, Apify (optional), CoinGecko Pro (optional)

### Setup

```bash
# Clone and install
git clone https://github.com/anjum-matin-git/Solana-Meme-Trader.git
cd Solana-Meme-Trader
npm install
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your API keys

# Ensure data directories exist
mkdir -p data/{predictions,training,models,coingecko}
```

### Running

```bash
# Option 1: Automated cycle (recommended for production)
# Runs continuously: 6h paper trading → 6h wait → verify → retrain → repeat
npm run cycle              # Run in foreground
nohup npm run cycle &      # Run in background

# Stop the cycle
npm run stop

# Option 2: Manual operation (for testing/development)
npm start                  # Start paper trader (real-time discovery)
npm run verify             # Verify outcomes after 6+ hours
npm run train              # Retrain models on new training data
```

### Enrichment Scripts (batch processing)

```bash
# Add Twitter features to existing predictions (requires Apify key)
python3 scripts/enrichment/enrich_with_apify.py

# Add developer history features (requires Helius key)
python3 scripts/enrichment/enrich_dev_history.py
```

## ML Pipeline Details

### Training

Training data comes from verified paper trading predictions. Each sample contains:
- 98-feature vector (extracted at token discovery time)
- Binary labels: `p2x`, `p5x`, `p10x`, `pRug` (verified 6h later)

The trainer applies:
1. **Log-transform** on skewed features (volumes, market cap, prices)
2. **Clipping** on extreme values (price changes capped at ±500%)
3. **RobustScaler** normalization (median/IQR-based, outlier-resistant)
4. **XGBoost** with conservative hyperparameters (max_depth=4, min_child_weight=5)
5. **Platt scaling** via `CalibratedClassifierCV` for calibrated probabilities
6. **5-fold stratified cross-validation** for evaluation

### Scoring

Composite score (0-100) from weighted model outputs:

```
score = p2x × 30 + p5x × 20 + p10x × 15 - pRug × 40
```

| Grade | Score | Interpretation |
|-------|-------|---------------|
| A | 80+ | Strong buy signal |
| B | 65-79 | Moderate opportunity |
| C | 50-64 | Neutral |
| D | 35-49 | Below average |
| F | <35 | Avoid / likely rug |

## API Dependencies

| API | Purpose | Rate Limit |
|-----|---------|-----------|
| [Helius RPC](https://helius.dev) | WebSocket, holder data, DAS | Varies by plan |
| [DexScreener](https://dexscreener.com) | Market data, token discovery | ~300/min |
| [RugCheck](https://rugcheck.xyz) | Security analysis, creator wallet | ~60/min |
| [Pump.fun](https://pump.fun) | Bonding curve status | ~30/min |
| [Apify](https://apify.com) | Twitter/X social data scraping | Pay per use |

## License

MIT
