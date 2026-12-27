#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: $0 BUILD_DIR MAINNET_DATASET [DEVICE=0]" >&2; exit 2
fi
out=$(realpath "$1")
dataset=$(realpath "$2")
device=${3:-0}
[[ -f "$dataset" ]] || exit 1
[[ "$device" =~ ^[0-9]+$ ]] || exit 2
log=$(mktemp -d "$out/ab-results.XXXXXX")
nvidia-smi > "$log/nvidia-smi-before.txt"
sha256sum "$dataset" > "$log/dataset.sha256"
for variant in baseline candidate; do
  "$out/$variant/neb-miner-gpu" --selftest --gpu-kernel table --dataset "$dataset" --devices "$device" 2>&1 | tee "$log/$variant-selftest.txt"
done
"$out/baseline/bench_combined" "$dataset" "$device" direct | tee "$log/direct.txt"
# A-B-B-A controls for warm-up/thermal drift. Candidate and baseline use identical dataset, fixed seed, header and count.
for round in baseline:1 candidate:1 candidate:2 baseline:2; do
  variant=${round%:*}; id=${round#*:}
  "$out/$variant/bench_combined" "$dataset" "$device" table | tee "$log/$variant-$id.txt"
done
nvidia-smi > "$log/nvidia-smi-after.txt"
python3 - "$log" <<'PY'
from pathlib import Path
from statistics import median
import sys
p=Path(sys.argv[1])
def load(name):
    line=(p/(name+'.txt')).read_text().strip().splitlines()[-1]
    return dict(x.split('=',1) for x in line.split() if '=' in x)
base=[load('baseline-'+str(i)) for i in [1,2]]
cand=[load('candidate-'+str(i)) for i in [1,2]]
direct=load('direct')
results=base+cand+[direct]
for field in ['attempts','hits','sorted_hits_blake3']:
    assert len({r[field] for r in results}) == 1, 'Correctness mismatch: '+field
b=median(float(r['median_hs']) for r in base)
c=median(float(r['median_hs']) for r in cand)
d=float(direct['median_hs'])
print(f'baseline table {b:.1f} H/s; direct {d:.1f} H/s; candidate {c:.1f} H/s')
print(f'candidate/table {c/b:.3f}x; candidate/best official {c/max(b,d):.3f}x')
print('LAB GATE '+('PASS (requires pool comparison)' if c/max(b,d)>=2 else 'FAIL (below 2x)'))
print(f'Full logs: {p}')
PY
