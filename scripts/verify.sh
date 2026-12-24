#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== Gate 1/6: Build raw ARM64 NEON Mach-O binary ==="
python3 silicon/build_rdrobust.py

echo "=== Gate 2/6: Build matched-algorithm C baselines (scalar & 2-lane SIMD, clang -O3 -mcpu=native) ==="
mkdir -p build
clang -O3 -mcpu=native -Wall -Wextra -o build/rdrobust_c baselines/c/rdrobust_c.c -lm
clang -O3 -mcpu=native -Wall -Wextra -o build/rdrobust_c_simd baselines/c/rdrobust_c_simd.c -lm

echo "=== Gate 3/6: Binary hygiene, codesign, NEON opcodes & zero-leak tests ==="
uv run --with pytest python3 -m pytest -v tests/test_binary_hygiene.py

echo "=== Gate 4/6: Class A numerical parity, singularity & bounds-validation tests ==="
uv run --with pytest --with rdrobust --with numpy --with pandas python3 -m pytest -v tests/test_parity.py

echo "=== Gate 5/6: Verify SHA-256 checksums, data manifest & benchmark receipt integrity ==="
python3 -c "
import hashlib, json, pathlib

def sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

manifest = json.loads(pathlib.Path('data/manifest.json').read_text())
receipt = json.loads(pathlib.Path('data/benchmark_results.json').read_text())

# 1. Recompute SHA-256 of raw CSV
csv_p = pathlib.Path('data') / manifest['raw_csv']['file']
assert csv_p.exists(), f'Missing {csv_p}'
assert sha256(csv_p) == manifest['raw_csv']['sha256'], 'Raw CSV SHA-256 mismatch!'
assert manifest['raw_csv']['complete_cases_margin_vote'] == 1297

# 2. Recompute SHA-256 and byte length of every packed binary input
for name, meta in manifest['packed_binaries'].items():
    bp = pathlib.Path('data') / meta['file']
    assert bp.exists(), f'Missing packed binary {bp}'
    assert bp.stat().st_size == meta['bytes'], f'Size mismatch for {name}'
    assert sha256(bp) == meta['sha256'], f'SHA-256 mismatch for {name}'

# 3. Bind benchmark receipt to current on-disk executables
arm_p = pathlib.Path('dist/rdrobust_arm64')
c_scal_p = pathlib.Path('build/rdrobust_c')
c_simd_p = pathlib.Path('build/rdrobust_c_simd')
assert arm_p.stat().st_size == receipt['binary']['total_bytes'] <= 65536
assert sha256(arm_p) == receipt['binary']['sha256'], 'dist/rdrobust_arm64 SHA-256 differs from benchmark_results.json (re-run benchmark.py!)'
assert sha256(c_scal_p) == receipt['binary']['c_scalar_sha256'], 'build/rdrobust_c SHA-256 differs from benchmark_results.json!'
assert sha256(c_simd_p) == receipt['binary']['c_simd_sha256'], 'build/rdrobust_c_simd SHA-256 differs from benchmark_results.json!'

# 4. Verify numerical parity thresholds and figure
assert receipt['overall_parity']['parity_class'] == 'Class A'
assert receipt['overall_parity']['max_abs_err_vs_rdrobust'] <= 1e-11
assert receipt['overall_parity']['max_rel_err_vs_rdrobust'] <= 1e-10
fig_p = pathlib.Path('assets/rdrobust_benchmark.png')
assert fig_p.exists() and fig_p.stat().st_size > 10000
print(f'Verified SHA-256 of CSV + {len(manifest[\"packed_binaries\"])} packed binaries + 3 executables + figure OK')
"

echo "=== Gate 6/6: CI cost guard (zero hosted workflows) ==="
if [ -d ".github/workflows" ]; then
    echo "FAIL: .github/workflows must not exist"
    exit 1
fi
if [ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ]; then
    "$HOME/dotfiles/bin/gh-actions-cost-guard" "$REPO_ROOT"
else
    echo "gh-actions-cost-guard not found; confirmed zero .github/workflows"
fi

echo "=== ALL 6 GATES PASSED ==="
