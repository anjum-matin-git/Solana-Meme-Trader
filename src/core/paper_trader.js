#!/usr/bin/env node
/**
 * Solana Meme Trader - Paper Trading Engine
 * 
 * Real-time Solana memecoin discovery and ML-powered prediction system.
 * Discovers new tokens via multiple sources, extracts 98 features per token,
 * and generates ML predictions using calibrated XGBoost models.
 * 
 * Token Discovery Sources:
 *   1. Helius WebSocket  - Real-time pump.fun transaction monitoring
 *   2. DexScreener Profiles - Trending new token listings
 *   3. DexScreener Boosts - Community-boosted tokens
 *   4. DexScreener Search - Keyword-based new Solana memecoin discovery
 * 
 * Feature Pipeline (98 features):
 *   - 93 base features: market metrics, on-chain data, risk signals, holder analysis
 *   - 3 Twitter social features: mentions, engagement, velocity (via Apify)
 *   - 2 developer history features: launch count, success rate (via Helius DAS)
 * 
 * ML Models: 4 calibrated XGBoost classifiers (p2x, p5x, p10x, pRug)
 * 
 * Output: data/predictions/predictions.json
 * 
 * @requires HELIUS_API_KEY - Set in .env file
 */

require('dotenv').config({ path: require('path').resolve(__dirname, '..', '..', '.env') });
const fs = require('fs');
const path = require('path');
const { execSync } = require('child_process');
const WebSocket = require('ws');

// Config
const HELIUS_WS_URL = `wss://mainnet.helius-rpc.com/?api-key=${process.env.HELIUS_API_KEY}`;
const PUMP_FUN_PROGRAM = '6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P';
const DEXSCREENER_API = 'https://api.dexscreener.com/latest/dex/tokens';

const DATA_DIR = path.join(__dirname, '..', '..', 'data', 'predictions');
const PREDICTIONS_FILE = path.join(DATA_DIR, 'predictions.json');

const POLL_INTERVAL = 60000;   // DexScreener poll every 60s
const MIN_MCAP = 500;          // Minimum market cap
const BATCH_DELAY = 3000;      // Delay between processing tokens
const WS_PROCESS_DELAY = 5000; // Wait 5s after WS detection before staging
const MATURATION_DELAY = 20 * 60 * 1000; // Wait 20min before feature extraction
                                          // (Twitter features need ~30min of social data)

// ANSI color codes for console output
const colors = {
  green: '\x1b[32m',
  orange: '\x1b[38;5;214m',
  yellow: '\x1b[33m',
  red: '\x1b[31m',
  gray: '\x1b[90m',
  reset: '\x1b[0m'
};

// Ensure directory
if (!fs.existsSync(DATA_DIR)) {
  fs.mkdirSync(DATA_DIR, { recursive: true });
}

// Load predictions
let predictions = { predictions: [] };
if (fs.existsSync(PREDICTIONS_FILE)) {
  try {
    predictions = JSON.parse(fs.readFileSync(PREDICTIONS_FILE, 'utf8'));
    console.log(`Loaded ${predictions.predictions.length} existing predictions`);
  } catch (err) {
    console.log('Starting fresh');
  }
}

const seenTokens = new Set(predictions.predictions.map(p => p.mint));
const stagingQueue = [];    // Tokens waiting for 20min maturation
const processingQueue = [];  // Tokens ready for feature extraction
let stats = { ws_detected: 0, dex_detected: 0, processed: 0, saved: 0, errors: 0, skipped: 0, ws_reconnects: 0, staged: 0 };
let pollCount = 0;

console.log(`
  ========================================================
     Solana Meme Trader - PAPER TRADER
     Sources: Helius WebSocket + DexScreener
     98 features (93 base + 3 Twitter + 2 Dev) + XGBoost ML
     Maturation delay: ${MATURATION_DELAY / 60000}min before extraction
  ========================================================
`);

// ========== HELIUS WEBSOCKET ==========

let ws = null;
let wsAlive = false;
let wsConsecutiveErrors = 0;
const MAX_WS_RETRIES = 5;
let wsDisabled = false;

function connectWebSocket() {
  if (wsDisabled) return;
  try {
    ws = new WebSocket(HELIUS_WS_URL);

    ws.on('open', () => {
      console.log(`[${ts()}] [WS] Connected to Helius`);
      wsAlive = true;
      wsConsecutiveErrors = 0;

      // Subscribe to pump.fun program logs
      ws.send(JSON.stringify({
        jsonrpc: '2.0',
        id: 1,
        method: 'logsSubscribe',
        params: [
          { mentions: [PUMP_FUN_PROGRAM] },
          { commitment: 'confirmed' }
        ]
      }));
    });

    let wsMessageCount = 0;
    ws.on('message', (data) => {
      try {
        const msg = JSON.parse(data.toString());

        // Skip subscription confirmation
        if (msg.id === 1) {
          console.log(`[${ts()}] [WS] Subscribed to pump.fun (id: ${msg.result})`);
          return;
        }

        wsMessageCount++;
        if (wsMessageCount % 1000 === 0) {
          console.log(`[${ts()}] [WS] Messages: ${wsMessageCount}, tokens detected: ${stats.ws_detected}`);
        }

        const result = msg.params?.result;
        if (!result?.value) return;

        const logs = result.value.logs || [];
        const logStr = logs.join('\n');

        // Pump.fun token creation uses "Create" instruction
        // Also detect InitializeMint (SPL Token) and MintTo events
        const isCreation = logStr.includes('Instruction: Create') ||
                          logStr.includes('InitializeMint') ||
                          logStr.includes('MintTo') ||
                          logStr.includes('Instruction: Initialize');

        if (isCreation) {
          // Extract any pump.fun mint address (ends in "pump")
          const mintMatch = logStr.match(/([A-HJ-NP-Za-km-z1-9]{32,44}pump)/);
          if (mintMatch && !seenTokens.has(mintMatch[1])) {
            const mint = mintMatch[1];
            seenTokens.add(mint);
            stats.ws_detected++;
            console.log(`[${ts()}] [WS] New token: ${mint.slice(0,12)}... (staging for ${MATURATION_DELAY/60000}min)`);
            setTimeout(() => {
              stagingQueue.push({ mint, source: 'helius_ws', discoveredAt: Date.now() });
              stats.staged++;
            }, WS_PROCESS_DELAY);
          }
        }

        // Also detect from account keys in the transaction signature
        // Pump.fun buy/sell transactions reference the token mint
        if (!isCreation && logStr.includes('Program 6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P')) {
          // Extract pump token addresses from the full log
          const allMints = logStr.matchAll(/([A-HJ-NP-Za-km-z1-9]{32,44}pump)/g);
          for (const match of allMints) {
            const mint = match[1];
            if (!seenTokens.has(mint)) {
              seenTokens.add(mint);
              stats.ws_detected++;
              // Don't log every single trade, just count
              if (stats.ws_detected <= 5 || stats.ws_detected % 20 === 0) {
                console.log(`[${ts()}] [WS] Token from trade: ${mint.slice(0,12)}... (#${stats.ws_detected}) (staging)`);
              }
              setTimeout(() => {
                stagingQueue.push({ mint, source: 'helius_ws', discoveredAt: Date.now() });
                stats.staged++;
              }, WS_PROCESS_DELAY);
            }
          }
        }
      } catch (e) {
        console.log(`[${ts()}] [WS] Parse error: ${e.message}`);
      }
    });

    ws.on('close', () => {
      wsAlive = false;
      stats.ws_reconnects++;
      wsConsecutiveErrors++;
      if (wsConsecutiveErrors >= MAX_WS_RETRIES) {
        wsDisabled = true;
        console.log(`[${ts()}] [WS] Failed ${MAX_WS_RETRIES} times (likely plan limitation). Running in DexScreener-only mode.`);
      } else {
        console.log(`[${ts()}] [WS] Disconnected, retrying in 5s... (attempt ${wsConsecutiveErrors}/${MAX_WS_RETRIES})`);
        setTimeout(connectWebSocket, 5000);
      }
    });

    ws.on('error', (err) => {
      console.log(`[${ts()}] [WS] Error: ${err.message}`);
    });

    // Ping to keep alive
    const pingInterval = setInterval(() => {
      if (ws.readyState === WebSocket.OPEN) {
        ws.ping();
      } else {
        clearInterval(pingInterval);
      }
    }, 30000);

  } catch (e) {
    console.log(`[${ts()}] [WS] Connection failed: ${e.message}`);
    wsConsecutiveErrors++;
    if (wsConsecutiveErrors >= MAX_WS_RETRIES) {
      wsDisabled = true;
      console.log(`[${ts()}] [WS] Giving up after ${MAX_WS_RETRIES} failures. DexScreener-only mode.`);
    } else {
      setTimeout(connectWebSocket, 10000);
    }
  }
}

// ========== DEXSCREENER POLLING ==========

async function discoverFromDexScreener() {
  pollCount++;
  const discovered = [];

  // Source 1: Token profiles (trending new tokens)
  try {
    const res = await fetch('https://api.dexscreener.com/token-profiles/latest/v1');
    if (res.ok) {
      const data = await res.json();
      const solTokens = (Array.isArray(data) ? data : []).filter(t => t.chainId === 'solana');
      for (const t of solTokens) {
        if (t.tokenAddress && !seenTokens.has(t.tokenAddress)) {
          discovered.push({ mint: t.tokenAddress, source: 'dex_profiles' });
        }
      }
    }
  } catch (e) {}

  // Source 2: Token boosts
  try {
    const res = await fetch('https://api.dexscreener.com/token-boosts/latest/v1');
    if (res.ok) {
      const data = await res.json();
      const solTokens = (Array.isArray(data) ? data : []).filter(t => t.chainId === 'solana');
      for (const t of solTokens) {
        if (t.tokenAddress && !seenTokens.has(t.tokenAddress)) {
          discovered.push({ mint: t.tokenAddress, source: 'dex_boosts' });
        }
      }
    }
  } catch (e) {}

  // Source 3: Search (rotate terms)
  const searchTerms = ['solana pump', 'pump.fun', 'memecoin solana', 'new solana'];
  const term = searchTerms[pollCount % searchTerms.length];
  try {
    const res = await fetch(`https://api.dexscreener.com/latest/dex/search/?q=${encodeURIComponent(term)}`);
    if (res.ok) {
      const data = await res.json();
      const pairs = (data.pairs || []).filter(p => p.chainId === 'solana');
      for (const p of pairs) {
        const mint = p.baseToken?.address;
        if (mint && !seenTokens.has(mint)) {
          discovered.push({ mint, source: 'dex_search', pair: p });
        }
      }
    }
  } catch (e) {}

  // Deduplicate and stage (not process yet — wait for maturation)
  const uniqueMints = new Set();
  for (const d of discovered) {
    if (!uniqueMints.has(d.mint)) {
      uniqueMints.add(d.mint);
      seenTokens.add(d.mint);
      stagingQueue.push({ ...d, discoveredAt: Date.now() });
      stats.dex_detected++;
      stats.staged++;
    }
  }

  if (uniqueMints.size > 0) {
    console.log(`[${ts()}] [DEX] Discovered ${uniqueMints.size} new tokens (poll #${pollCount})`);
  }
}

// ========== TOKEN PROCESSING ==========

/**
 * Move matured tokens from staging to processing queue.
 * Tokens wait MATURATION_DELAY (20min) so Twitter social data has
 * time to accumulate before we extract features.
 */
function promoteMaturedTokens() {
  const now = Date.now();
  let promoted = 0;
  
  // Check staging queue from front (oldest first)
  while (stagingQueue.length > 0) {
    const token = stagingQueue[0];
    const age = now - token.discoveredAt;
    
    if (age >= MATURATION_DELAY) {
      stagingQueue.shift();
      processingQueue.push(token);
      promoted++;
    } else {
      // Rest are newer, stop checking
      break;
    }
  }
  
  if (promoted > 0) {
    const nextReady = stagingQueue.length > 0
      ? Math.ceil((MATURATION_DELAY - (now - stagingQueue[0].discoveredAt)) / 60000)
      : 0;
    console.log(`[${ts()}] Promoted ${promoted} matured tokens → processing queue (${processingQueue.length} ready, ${stagingQueue.length} staging${nextReady ? `, next in ${nextReady}min` : ''})`);
  }
}

async function processQueue() {
  while (processingQueue.length > 0) {
    const token = processingQueue.shift();
    try {
      await processToken(token);
    } catch (err) {
      const isTimeout = err.message?.includes('ETIMEDOUT');
      const isFetchFail = err.message?.includes('fetch failed');
      
      // Only log timeouts and critical errors, not common network failures
      if (isTimeout) {
        console.log(`${colors.gray}[${ts()}] ⏱ Timeout: ${token.mint?.slice(0,12)}...${colors.reset}`);
      } else if (!isFetchFail) {
        console.log(`${colors.red}[${ts()}] Error: ${err.message?.slice(0, 80)}${colors.reset}`);
      }
      stats.errors++;
    }
    await sleep(BATCH_DELAY);
  }
}

async function processToken({ mint, source, pair }) {
  // Get DexScreener data if we don't have pair data
  if (!pair) {
    // Retry DexScreener fetch up to 2 times on failure
    let dexRes, dexData;
    for (let attempt = 1; attempt <= 2; attempt++) {
      try {
        dexRes = await fetch(`${DEXSCREENER_API}/${mint}`);
        if (!dexRes.ok) throw new Error(`HTTP ${dexRes.status}`);
        dexData = await dexRes.json();
        break; // Success
      } catch (err) {
        if (attempt === 2) throw new Error('fetch failed'); // Final attempt failed
        await sleep(1000); // Wait 1s before retry
      }
    }
    const pairs = dexData.pairs || [];
    if (!pairs.length) { stats.skipped++; return; }
    pair = pairs.reduce((best, p) => {
      const liq = parseFloat(p.liquidity?.usd || 0);
      return liq > parseFloat(best.liquidity?.usd || 0) ? p : best;
    }, pairs[0]);
  }

  const mcap = parseFloat(pair.marketCap || 0);
  const volume5m = parseFloat(pair.volume?.m5 || 0);
  const symbol = pair.baseToken?.symbol || '???';

  // Filter: need some market cap
  if (mcap < MIN_MCAP && volume5m < 100) {
    stats.skipped++;
    return;
  }

  console.log(`[${ts()}] ${symbol} | MCap: $${mcap.toLocaleString()} | Vol5m: $${volume5m.toFixed(0)} | via ${source}`);

  // Extract 98 features (pass creation time for accurate Twitter filtering)
  const pairCreatedAt = pair.pairCreatedAt || Date.now(); // Fallback to now if missing
  const extractorPath = path.join(__dirname, '..', 'ml', 'features', 'extractor.py');
  const cmd = `python3 ${extractorPath} ${mint} ${pairCreatedAt}`;
  const output = execSync(cmd, { encoding: 'utf8', timeout: 90000 }); // 90s for Twitter + all API calls
  const result = JSON.parse(output);

  if (!result.success || !result.features || result.feature_count !== 98) {
    stats.errors++;
    console.log(`   ⚠️  Feature extraction failed or wrong count (expected 98, got ${result.feature_count || 0})`);
    return;
  }

  // ML prediction
  const predictorPath = path.join(__dirname, '..', 'ml', 'inference', 'predictor.py');
  const predCmd = `echo '${JSON.stringify({features: result.features})}' | python3 ${predictorPath}`;
  const predOutput = execSync(predCmd, { encoding: 'utf8', timeout: 10000 });
  const prediction = JSON.parse(predOutput.trim());

  // Color code based on grade
  let gradeColor = colors.reset;
  if (prediction.grade === 'A') gradeColor = colors.green;
  else if (prediction.grade === 'B') gradeColor = colors.orange;
  else if (prediction.grade === 'C') gradeColor = colors.yellow;
  else if (prediction.grade === 'D' || prediction.grade === 'F') gradeColor = colors.gray;
  
  console.log(`   Score: ${prediction.score.toFixed(1)} ${gradeColor}(${prediction.grade})${colors.reset} | P(2x): ${(prediction.p2x*100).toFixed(0)}% P(5x): ${(prediction.p5x*100).toFixed(0)}% P(rug): ${(prediction.pRug*100).toFixed(0)}%`);

  const record = {
    mint,
    ticker: symbol,
    name: pair.baseToken?.name || 'Unknown',
    timestamp: Date.now(),
    verifyAt: Date.now() + (6 * 60 * 60 * 1000),
    verified: false,
    featureVector: result.features,
    featureCount: 98,
    prediction: {
      p2x: prediction.p2x,
      p5x: prediction.p5x,
      p10x: prediction.p10x,
      pRug: prediction.pRug,
      score: prediction.score,
      grade: prediction.grade
    },
    entryPrice: parseFloat(pair.priceUsd || 0),
    entryMcap: mcap,
    source
  };

  predictions.predictions.push(record);
  fs.writeFileSync(PREDICTIONS_FILE, JSON.stringify(predictions, null, 2));
  stats.saved++;
  stats.processed++;
  console.log(`   SAVED #${predictions.predictions.length}`);
}

// ========== UTILS ==========

function ts() { return new Date().toLocaleTimeString(); }
function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

function printStats() {
  const wsStatus = wsDisabled ? 'DISABLED' : (wsAlive ? 'CONNECTED' : 'DISCONNECTED');
  const nextMatured = stagingQueue.length > 0
    ? Math.ceil((MATURATION_DELAY - (Date.now() - stagingQueue[0].discoveredAt)) / 60000)
    : '-';
  console.log(`\n--- [${ts()}] WS:${wsStatus}(${stats.ws_reconnects}rc) | WS:${stats.ws_detected} DEX:${stats.dex_detected} | Staging:${stagingQueue.length}(next:${nextMatured}min) Queue:${processingQueue.length} | P:${stats.processed} S:${stats.saved} E:${stats.errors} Skip:${stats.skipped} | Total:${predictions.predictions.length} ---\n`);
}

// ========== MAIN ==========

// Start WebSocket for real-time detection
connectWebSocket();

// Start DexScreener polling alongside
async function dexPoll() {
  try {
    await discoverFromDexScreener();
    await processQueue();
  } catch (err) {
    console.log(`[${ts()}] Poll error: ${err.message}`);
  }
}

// Process queue periodically (promotes matured tokens, then processes)
setInterval(async () => {
  try {
    promoteMaturedTokens();
    await processQueue();
  } catch (e) {}
}, 10000);

// DexScreener poll
dexPoll();
setInterval(dexPoll, POLL_INTERVAL);
setInterval(printStats, 3 * 60 * 1000);

// Promote check every 60s (in addition to the 10s process loop)
setInterval(promoteMaturedTokens, 60000);

// Catch unhandled errors
process.on('uncaughtException', (err) => {
  console.log(`[${ts()}] UNCAUGHT: ${err.message}`);
});
process.on('unhandledRejection', (err) => {
  console.log(`[${ts()}] UNHANDLED REJECTION: ${err?.message || err}`);
});

console.log(`WebSocket: ${HELIUS_WS_URL.split('?')[0]}...`);
console.log(`DexScreener polling every ${POLL_INTERVAL/1000}s`);
console.log(`Current predictions: ${predictions.predictions.length}`);
console.log(`Waiting for tokens...\n`);
