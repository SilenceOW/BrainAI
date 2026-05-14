#!/usr/bin/env bash
# rsync-from-local.sh — run from YOUR LOCAL MACHINE (not the server).
# Use when you haven't pushed code to GitHub yet and want to sync directly.
#
# Usage (from the repo root on your Mac):
#   bash code/deploy/rsync-from-local.sh
#
# Or with a custom server user:
#   SERVER_USER=ubuntu bash code/deploy/rsync-from-local.sh

set -euo pipefail

SERVER_IP="${SERVER_IP:-185.185.142.8}"
SERVER_USER="${SERVER_USER:-root}"
REMOTE_PATH="/opt/brainai/code"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "==> Syncing ${CODE_DIR}/ → ${SERVER_USER}@${SERVER_IP}:${REMOTE_PATH}/"
echo "    (excludes: .git, .venv, __pycache__, node_modules, .next, logs/, experiments/)"
echo ""

# Create remote dir if it doesn't exist
ssh "${SERVER_USER}@${SERVER_IP}" "mkdir -p ${REMOTE_PATH}"

rsync -avz --progress \
  --exclude='.git/' \
  --exclude='.venv/' \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='node_modules/' \
  --exclude='.next/' \
  --exclude='logs/' \
  --exclude='experiments/' \
  --exclude='.env' \
  --exclude='.env.prod' \
  "${CODE_DIR}/" \
  "${SERVER_USER}@${SERVER_IP}:${REMOTE_PATH}/"

echo ""
echo "==> Sync complete."
echo "    On the server, run:"
echo "    cd ${REMOTE_PATH}/deploy && bash deploy.sh"
