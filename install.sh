#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="${FORNAX_BIN_DIR:-$HOME/.local/bin}"

if ! command -v cargo >/dev/null 2>&1; then
  echo "cargo is required to build fornax; install Rust from https://rustup.rs" >&2
  exit 1
fi

mkdir -p "$BIN_DIR"

(cd "$SCRIPT_DIR" && CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-3}" cargo build --release --locked)

install -m 755 "$SCRIPT_DIR/target/release/fornax" "$BIN_DIR/fornax"
for alias in fornax-mcp fornax-daemon fornax-relay; do
  ln -sf "$BIN_DIR/fornax" "$BIN_DIR/$alias"
done

"$BIN_DIR/fornax" doctor || true
