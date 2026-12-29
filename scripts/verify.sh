#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "==> 1. Verifying zero .github/workflows files exist..."
if [[ -d ".github/workflows" ]] && [[ -n "$(find .github/workflows -type f 2>/dev/null)" ]]; then
    echo "ERROR: .github/workflows files are forbidden; CI must remain 100% local." >&2
    exit 1
fi
echo "OK: zero .github/workflows files."

echo "==> 2. Checking formatting (cargo fmt --all -- --check)..."
cargo fmt --all -- --check

echo "==> 3. Running clippy (cargo clippy --workspace --all-targets -- -D warnings)..."
cargo clippy --workspace --all-targets -- -D warnings

echo "==> 4. Running full release test suite (cargo test --workspace --release)..."
cargo test --workspace --release

echo "==> All local verification gates passed cleanly."
