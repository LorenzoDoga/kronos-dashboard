#!/usr/bin/env bash
# Prepara l'ambiente: clona Kronos (commit fissato) e installa le dipendenze.
set -euo pipefail
cd "$(dirname "$0")"

KRONOS_COMMIT=67b630e67f6a18c9e9be918d9b4337c960db1e9a
if [ ! -d vendor/Kronos ]; then
  git clone https://github.com/shiyu-coder/Kronos.git vendor/Kronos
fi
git -C vendor/Kronos fetch --depth 1 origin "$KRONOS_COMMIT" 2>/dev/null || true
git -C vendor/Kronos checkout -q "$KRONOS_COMMIT"

if command -v uv >/dev/null; then
  uv venv --python 3.12 .venv
  uv pip install --python .venv -r requirements.txt
else
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi
echo "Pronto. Prova: .venv/bin/python -m kronosdash.backtest --origins 10"
