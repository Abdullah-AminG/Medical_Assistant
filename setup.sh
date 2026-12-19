#!/usr/bin/env bash
# New independent environment. Does not copy or change the old project's venv or database.
set -euo pipefail
cd "$(dirname "$0")"
PY=python3.12
command -v "$PY" >/dev/null 2>&1 || PY=python3
echo "Using Python: $($PY --version)"
if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch || uv pip install --python .venv/bin/python torch
    uv pip install --python .venv/bin/python -r requirements.txt
else
    "$PY" -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch || .venv/bin/python -m pip install torch
    .venv/bin/python -m pip install -r requirements.txt
fi
if command -v uv >/dev/null 2>&1; then
    uv pip check --python .venv/bin/python
else
    .venv/bin/python -m pip check
fi
printf '\nSetup complete. Run: .venv/bin/python preflight.py\n'
