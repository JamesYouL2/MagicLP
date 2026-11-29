#!/usr/bin/env bash
# Put the spike binaries into a phase-rs checkout and build them.
#
#   ml/phase_spike/setup_phase.sh <phase checkout at 6ffe803 (v0.136.0)>
#
# The checkout needs its card data first (scripts/gen-card-data.sh writes
# client/public/card-data.json; give the build ~10 GB RAM). The adapter's
# consts.rs and net.rs are generated from MagicLP's own mlp_actor sources, so
# the network code is never forked.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
phase=$1
actor=$repo/src-tauri/sim/examples/mlp_actor
bin=$phase/crates/phase-ai/src/bin
mkdir -p "$bin/mlp_adapter"
cp "$here/mlp_spike.rs" "$bin/"
cp "$here/mlp_adapter/encode.rs" "$here/mlp_adapter/main.rs" "$bin/mlp_adapter/"
python3 - "$actor/encode.rs" "$bin/mlp_adapter/consts.rs" <<'PY'
import sys
src = open(sys.argv[1]).read()
start = src.index('pub const ENCODING')
consts = src[start:src.index('/// Card identity')]
encoded = src[src.index('/// One encoded decision'):src.index('fn clamp8')]
open(sys.argv[2], 'w').write('//! Generated from mlp_actor/encode.rs by setup_phase.sh.\n#![allow(dead_code)]\n' + consts + encoded)
PY
sed -e '/^#\[cfg(test)\]$/d' -e '/^#\[path = "net_tests.rs"\]$/d' -e '/^mod tests;$/d' \
    -e 's/use crate::encode::{/use crate::consts::{/' "$actor/net.rs" > "$bin/mlp_adapter/net.rs"
toml=$phase/crates/phase-ai/Cargo.toml
grep -q 'name = "mlp-spike"' "$toml" || printf '\n[[bin]]\nname = "mlp-spike"\npath = "src/bin/mlp_spike.rs"\ntest = false\n' >> "$toml"
grep -q 'name = "mlp-adapter"' "$toml" || printf '\n[[bin]]\nname = "mlp-adapter"\npath = "src/bin/mlp_adapter/main.rs"\ntest = false\n' >> "$toml"
cd "$phase"
cargo build -j 8 --profile server-release -p phase-ai --bin mlp-spike --bin mlp-adapter
