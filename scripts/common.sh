#!/bin/bash
# Sourced by every shell script: repo root from this file's location + machine-specific settings.
# Machine paths live in .env.local (not versioned; copy .env.example). Defaults: python / vllm on PATH.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/.env.local" ] && source "$ROOT/.env.local"
PY="${PYTHON:-python}"
VLLM="${VLLM:-vllm}"
cd "$ROOT"
