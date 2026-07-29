#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="$(cd "$ROOT_DIR/.." && pwd)/gym-macro-overcooked"
ENV_REPO_URL="${GYM_MACRO_OVERCOOKED_REPO:-https://github.com/Ptisni/gym-macro-overcooked.git}"
ENV_REF="${GYM_MACRO_OVERCOOKED_REF:-paper-release}"

if [ ! -d "$ENV_DIR/.git" ]; then
    git clone --branch "$ENV_REF" "$ENV_REPO_URL" "$ENV_DIR"
else
    git -C "$ENV_DIR" fetch --tags origin
    git -C "$ENV_DIR" checkout "$ENV_REF"
fi

uv python install 3.11
uv sync
uv pip install --editable "$ENV_DIR"

echo "Installed editable gym-macro-overcooked from $ENV_DIR"
echo "Re-run this script after uv sync if you want to keep the editable override."
