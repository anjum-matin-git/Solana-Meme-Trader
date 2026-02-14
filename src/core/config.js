/**
 * Solana Meme Trader - Configuration
 * 
 * Central configuration for the trading system.
 * All API keys and sensitive values loaded from environment variables (.env).
 * Copy .env.example to .env and fill in your keys before running.
 * 
 * @see .env.example for required environment variables
 */

require('dotenv').config();

module.exports = {
  // Wallet
  wallet: {
    address: process.env.WALLET_ADDRESS || ''
  },
  
  // Trading
  trading: {
    enabled: false,  // Start in paper trading mode
    positionSize: {
      min: 0.3,
      max: 0.5,
      default: 0.4
    },
    maxPositions: 3,
    stopLoss: 0.30,      // -30%
    takeProfit1: 2.0,    // 2x (sell 50%)
    takeProfit2: 3.0     // 3x (sell rest)
  },
  
  // ML Model
  ml: {
    minSamples: 20,       // Minimum samples to train
    retrainInterval: 50,  // Retrain every N trades
    modelPath: './ml/models'
  },
  
  // LLM
  llm: {
    enabled: true,
    model: 'anthropic/claude-3-haiku',
    maxTokensPerAnalysis: 500,
    rateLimit: 10  // Max calls per minute
  },
  
  // Signal Sources
  signals: {
    scanner: {
      enabled: true,
      interval: 15000,  // 15 seconds
      filters: {
        minVolume5m: 5000,
        maxAge: 120,     // minutes
        minHolders: 50
      }
    },
    twitter: {
      enabled: true,
      kols: [
        '@MustStopMurad',
        '@CrashiusClay69',
        '@Pentosh1',
        '@blknoiz06'
      ],
      vipWeight: 1.5
    },
    telegram: {
      enabled: true,
      channels: [],  // Will be configured
      vipWeight: 1.3
    }
  },
  
  // Analysis Thresholds
  thresholds: {
    minScore: 65,
    minExpectedReturn: 1.5,
    maxRiskScore: 0.6,
    minMLConfidence: 0.5
  },
  
  // Notifications
  notifications: {
    telegram: {
      enabled: true,
      chatId: process.env.TELEGRAM_CHAT_ID || '',
      alertOnBuy: true,
      alertOnSell: true,
      alertOnSignal: false  // High score signals
    }
  },
  
  // Helius RPC
  rpc: {
    endpoint: `https://mainnet.helius-rpc.com/?api-key=${process.env.HELIUS_API_KEY || ''}`,
    wsEndpoint: `wss://mainnet.helius-rpc.com/?api-key=${process.env.HELIUS_API_KEY || ''}`
  },
  
  // Logging
  logging: {
    level: 'info',
    file: './brain.log'
  }
};
