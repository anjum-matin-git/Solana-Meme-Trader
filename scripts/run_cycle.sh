#!/bin/bash

###############################################################################
# ALAN BRAIN v4.0 - Automated Trading Cycle
#
# Full cycle workflow:
#   1. Run paper trader for 6 hours (discover + predict tokens)
#   2. Stop paper trader
#   3. Wait 6 hours (let tokens mature for outcome verification)
#   4. Run verification (check outcomes, build training data)
#   5. Retrain models on updated training data
#   6. Repeat cycle
#
# Usage:
#   ./scripts/run_cycle.sh
#
# To run continuously:
#   nohup ./scripts/run_cycle.sh >> logs/cycle.log 2>&1 &
###############################################################################

set -e  # Exit on error

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

LOG_DIR="$PROJECT_ROOT/logs"
CYCLE_LOG="$LOG_DIR/cycle.log"
PAPER_TRADER_PID_FILE="$LOG_DIR/paper_trader.pid"

mkdir -p "$LOG_DIR"

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log() {
    echo -e "${BLUE}[$(date '+%Y-%m-%d %H:%M:%S')]${NC} $1" | tee -a "$CYCLE_LOG"
}

log_success() {
    echo -e "${GREEN}[$(date '+%Y-%m-%d %H:%M:%S')] ✓${NC} $1" | tee -a "$CYCLE_LOG"
}

log_warn() {
    echo -e "${YELLOW}[$(date '+%Y-%m-%d %H:%M:%S')] ⚠${NC} $1" | tee -a "$CYCLE_LOG"
}

log_error() {
    echo -e "${RED}[$(date '+%Y-%m-%d %H:%M:%S')] ✗${NC} $1" | tee -a "$CYCLE_LOG"
}

# Function to start paper trader
start_paper_trader() {
    log "Starting paper trader..."
    
    # Kill any existing instance
    if [ -f "$PAPER_TRADER_PID_FILE" ]; then
        OLD_PID=$(cat "$PAPER_TRADER_PID_FILE")
        if ps -p "$OLD_PID" > /dev/null 2>&1; then
            log_warn "Killing existing paper trader (PID: $OLD_PID)"
            kill "$OLD_PID" || true
            sleep 2
        fi
        rm -f "$PAPER_TRADER_PID_FILE"
    fi
    
    # Start new instance
    nohup node src/core/paper_trader.js >> "$LOG_DIR/paper_trader.log" 2>&1 &
    PAPER_TRADER_PID=$!
    echo "$PAPER_TRADER_PID" > "$PAPER_TRADER_PID_FILE"
    
    log_success "Paper trader started (PID: $PAPER_TRADER_PID)"
    
    # Verify it's running
    sleep 3
    if ps -p "$PAPER_TRADER_PID" > /dev/null 2>&1; then
        log_success "Paper trader confirmed running"
    else
        log_error "Paper trader failed to start - check logs/paper_trader.log"
        exit 1
    fi
}

# Function to stop paper trader
stop_paper_trader() {
    log "Stopping paper trader..."
    
    if [ -f "$PAPER_TRADER_PID_FILE" ]; then
        PID=$(cat "$PAPER_TRADER_PID_FILE")
        if ps -p "$PID" > /dev/null 2>&1; then
            kill "$PID"
            sleep 2
            
            # Force kill if still running
            if ps -p "$PID" > /dev/null 2>&1; then
                log_warn "Force killing paper trader"
                kill -9 "$PID" || true
            fi
            
            log_success "Paper trader stopped"
        else
            log_warn "Paper trader PID $PID not running"
        fi
        rm -f "$PAPER_TRADER_PID_FILE"
    else
        # Try to find and kill by process name
        pkill -f "paper_trader.js" || log_warn "No paper_trader.js process found"
    fi
}

# Function to run verification
run_verification() {
    log "Running verification..."
    
    VERIFY_LOG="$LOG_DIR/verify.log"
    python3 -u src/ml/evaluation/verify.py 2>&1 | tee "$VERIFY_LOG"
    
    if [ ${PIPESTATUS[0]} -eq 0 ]; then
        # Extract stats from log
        VERIFIED=$(grep "Total verified:" "$VERIFY_LOG" | tail -1 | awk '{print $3}')
        NEW=$(grep "Saved.*new verified results" "$VERIFY_LOG" | tail -1 | awk '{print $2}')
        log_success "Verification complete: $NEW new (total: $VERIFIED)"
    else
        log_error "Verification failed - check logs/verify.log"
        return 1
    fi
}

# Function to retrain models
retrain_models() {
    log "Retraining models..."
    
    TRAIN_LOG="$LOG_DIR/train.log"
    python3 -u src/ml/training/trainer.py 2>&1 | tee "$TRAIN_LOG"
    
    if [ ${PIPESTATUS[0]} -eq 0 ]; then
        # Extract accuracy from log
        P2X_ACC=$(grep "p2x: acc=" "$TRAIN_LOG" | tail -1 | sed 's/.*acc=\([0-9.]*\).*/\1/')
        log_success "Training complete (p2x accuracy: $P2X_ACC)"
    else
        log_error "Training failed - check logs/train.log"
        return 1
    fi
}

# Main cycle loop
CYCLE_NUM=1

log "=========================================="
log "ALAN BRAIN v4.0 - AUTOMATED CYCLE"
log "=========================================="

while true; do
    log ""
    log "=========================================="
    log "CYCLE #$CYCLE_NUM"
    log "=========================================="
    
    # Step 1: Run paper trader for 6 hours
    log "Step 1: Paper trading phase (6 hours)"
    start_paper_trader
    
    log "Paper trader running... will stop in 6 hours"
    log "Next step at: $(date -v+6H '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -d '+6 hours' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date)"
    
    sleep 21600  # 6 hours = 21600 seconds
    
    stop_paper_trader
    log_success "Step 1 complete"
    
    # Step 2: Wait 6 hours for tokens to mature
    log "Step 2: Maturation phase (6 hours wait)"
    log "Tokens aging... verification will run at: $(date -v+6H '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -d '+6 hours' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date)"
    
    sleep 21600  # 6 hours
    
    log_success "Step 2 complete"
    
    # Step 3: Run verification
    log "Step 3: Verification phase"
    if run_verification; then
        log_success "Step 3 complete"
    else
        log_error "Verification failed - skipping retraining"
        log "Waiting 1 hour before retrying cycle..."
        sleep 3600
        continue
    fi
    
    # Step 4: Retrain models
    log "Step 4: Retraining phase"
    if retrain_models; then
        log_success "Step 4 complete"
    else
        log_error "Training failed - but continuing with existing models"
    fi
    
    log_success "Cycle #$CYCLE_NUM complete!"
    log ""
    log "Next cycle (#$((CYCLE_NUM + 1))) starting in 10 seconds..."
    sleep 10
    
    CYCLE_NUM=$((CYCLE_NUM + 1))
done
