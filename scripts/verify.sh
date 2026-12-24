#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== Gate 1/6: Build raw ARM64 NEON Mach-O binary ==="
python3 silicon/build_rdrobust.py

echo "=== Gate 2/6: Build matched-algorithm C baseline (clang -O3 -mcpu=native) ==="
mkdir -p build
clang -O3 -mcpu=native -Wall -Wextra -o build/rdrobust_c baselines/c/rdrobust_c.c -lm

echo "=== Gate 3/6: Binary hygiene, codesign, NEON opcodes & zero-leak tests ==="
uv run --with pytest python3 -m pytest -v tests/test_binary_hygiene.py

echo "=== Gate 4/6: Exact Class A numerical parity tests vs C and live rdrobust ==="
uv run --with pytest --with rdrobust --with numpy --with pandas python3 -m pytest -v tests/test_parity.py

echo "=== Gate 5/6: Verify data manifest & benchmark receipt integrity ==="
python3 -c "
import json, pathlib
manifest = json.loads(pathlib.Path('data/manifest.json').read_text())
receipt = json.loads(pathlib.Path('data/benchmark_results.json').read_text())
assert manifest['raw_csv']['complete_cases_margin_vote'] == 1297
assert receipt['binary']['total_bytes'] <= 65536
assert receipt['overall_parity']['max_abs_err_vs_rdrobust'] <= 1e-11
assert receipt['overall_parity']['max_rel_err_vs_rdrobust'] <= 1e-10
assert pathlib.Path('assets/rdrobust_benchmark.png').exists()
print('Manifest + benchmark receipt + figure verified OK')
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
