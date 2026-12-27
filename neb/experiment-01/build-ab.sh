#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 ]]; then
  echo "Usage: $0 /path/to/neb-git-checkout /path/to/new-output-dir" >&2; exit 2
fi
assets=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(realpath "$1")
out=$(realpath -m "$2")
commit=2640e4c43a8db5a168accf7191d5aa3693468fb3
expected=928e0bce5873d7e34e22d515ad6d9c207867bebb
file=pow/gpu/nebhash2_table_cuda.cu
for x in git cargo nvcc; do command -v "$x" >/dev/null || { echo "Missing $x" >&2; exit 1; }; done
[[ ! -e "$out" ]] || { echo "Output already exists: $out" >&2; exit 1; }
git -C "$repo" cat-file -e "$commit^{commit}"
[[ $(git -C "$repo" rev-parse "$commit:$file") == "$expected" ]] || { echo "Source mismatch" >&2; exit 1; }
mkdir -p "$out"
git -C "$repo" worktree add --detach "$out/work" "$commit"
work="$out/work"
cp "$assets/bench_combined.rs" "$work/node/crates/neb-gpuminer/examples/"
export NEB_CUDA_ARCHS=86
export CARGO_TARGET_DIR="$out/target"
build() {
  (cd "$work/node" && cargo build --locked --release --features cuda -p neb-gpuminer --bin neb-miner-gpu --example bench_combined)
  mkdir "$out/$1"
  cp "$CARGO_TARGET_DIR/release/neb-miner-gpu" "$out/$1/"
  cp "$CARGO_TARGET_DIR/release/examples/bench_combined" "$out/$1/"
}
build baseline
git -C "$work" apply --check "$assets/neb-sm86-wmma.patch"
git -C "$work" apply "$assets/neb-sm86-wmma.patch"
build candidate
echo "Build finished. Run run-ab.sh with $out and your mainnet dataset. Do not use candidate for mining before tests."
