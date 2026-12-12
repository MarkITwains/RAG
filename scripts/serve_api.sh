#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ -f ".venv/Scripts/activate" ]; then
  source ".venv/Scripts/activate"
elif [ -f ".venv/bin/activate" ]; then
  source ".venv/bin/activate"
fi

if [ -f ".env" ]; then
  source "$(dirname "${BASH_SOURCE[0]}")/env_defaults.sh"
  pcb_rag_load_env_defaults .env
fi

# --loop asyncio：uvloop 与 query.py 的 nest_asyncio/run_until_complete 不兼容，
  #   Linux + uvicorn[standard] 默认 uvloop 时启动即崩（2026-09-20 实测，见历史版 TestRule.md）
uvicorn pcb_rag.api_server:app --host "${API_HOST:-0.0.0.0}" --port "${API_PORT:-8000}" --loop asyncio
