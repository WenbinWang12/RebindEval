#!/bin/bash
# Waits until a marker file exists, then runs e4f_chain.sh on an env file. 2026-11-22.
#   e4f_wait_then_chain.sh <marker file> <env file>
# Used on the host class that runs a block's spectral arms but not the learning-rate selection: the "spectral" stage
# of a block other than k0-o22 can only be registered once E4F_SPECTRAL_LR_DECISION.json is final (marker
# E4F_SPECTRAL_LR_DECISION.FINAL, written by e4f_spectral_followup.sh).
set -u
MARK=${1:?marker file}
ENVF=${2:?env file}
. "$ENVF"
LOG=$R/reports/RR_E4F_20261121/chain_${NAME}.log
echo "$(date '+%F %T %Z') waiting for $(basename "$MARK") before the chain starts (pid $$)" >> "$LOG"
until [ -f "$MARK" ]; do sleep 120; done
exec bash "$R/scripts/rr_e4f_stage_tools_20261121/e4f_chain.sh" "$ENVF"
