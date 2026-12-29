#!/usr/bin/env bash
# Builds the look-ahead for a page: `ahead_engine.js` and `ahead_engine.wasm`, into the folder
# given (dist here by default), beside the scripts of `js`.
#
#   crates/ygo-ahead/build.sh [FOLDER]
#
# Needs Rust with the wasm32-unknown-emscripten target and an Emscripten on the PATH, the one the
# page builds the rest with, and the submodules native/ygo-model-input and native/ygo-policies,
# with ocgcore and its lua in it.  CARGO_TARGET_DIR says where to build.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="${1:-$here/dist}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
command -v em++ > /dev/null || { echo "Emscripten is missing: em++ is not on the PATH" >&2; exit 1; }

target=wasm32-unknown-emscripten
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$root/target/ahead}"
export CARGO_BUILD_BUILD_DIR="$CARGO_TARGET_DIR"
# Vector instructions, which every browser has had since 2023.  The engine throws C++ exceptions.
export RUSTFLAGS="-C target-feature=+simd128 -C strip=symbols"
export CFLAGS_wasm32_unknown_emscripten="-fwasm-exceptions"
export CXXFLAGS_wasm32_unknown_emscripten="-fwasm-exceptions -msimd128 -include $here/src/arena.h"
export CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_LINKER=em++
cd "$root"
cargo build --release --target "$target" -p ygo-ahead
cp "$CARGO_TARGET_DIR/$target/release"/ahead_engine.{js,wasm} "$out/"
cp "$here"/js/*.js "$here"/js/*.d.ts "$out/"
ls -l "$out"
