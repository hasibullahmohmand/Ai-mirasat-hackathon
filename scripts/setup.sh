#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

echo "=== NoseLab Setup ==="

# 1. Create Python 3.11 virtual environment using uv (preferred) or python3.11
if [ ! -d ".venv" ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.11 .venv
  elif command -v python3.11 >/dev/null 2>&1; then
    python3.11 -m venv .venv
  else
    python3 -m venv .venv
  fi
fi

# 2. Install PyTorch CUDA 12.8 for Blackwell/RTX 50xx (sm_120) support + remaining deps
if command -v uv >/dev/null 2>&1; then
  UV_HTTP_TIMEOUT=300 UV_CONCURRENT_DOWNLOADS=2 uv pip install --python .venv/bin/python \
    --index-url https://download.pytorch.org/whl/cu128 torch torchvision
  uv pip install --python .venv/bin/python -r requirements.txt
else
  .venv/bin/python -m pip install --upgrade pip setuptools wheel
  .venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
  .venv/bin/python -m pip install -r requirements.txt
fi

# 3. Ensure .env and model cache directories exist
if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp .env.example .env
fi

.venv/bin/python - <<'PY'
from backend.config import get_settings
s = get_settings()
print(f"MODEL_ROOT resolved to: {s.model_root}")
if s.model_root_info[2]:
    print("NOTE:", s.model_root_info[2])
PY

# 4. Install frontend dependencies
if [ -d "frontend" ] && [ -f "frontend/package.json" ]; then
  echo "Installing frontend npm packages..."
  (cd frontend && npm install)
fi

echo "Setup complete. Verify models with: .venv/bin/python scripts/verify_models.py"
