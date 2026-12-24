"""Full parity & performance benchmark: Raw ARM64 NEON vs Vectorized C vs Scalar C vs Python rdrobust.

Measures BOTH compute-only (native hardware `cntvct_el0` / in-process Python `perf_counter_ns`)
AND end-to-end wall-clock (full subprocess spawn + file I/O + compute + binary output write)
on the real Cattaneo-Frandsen-Titiunik (2015) U.S. Senate RD dataset (1,297 complete obs, 1914-2004).

Uses interleaved trials across all three native executables (`dist/rdrobust_arm64`,
`build/rdrobust_c_simd`, `build/rdrobust_c`) and >= 5 trials for Python `rdrobust` with
pandas `.iloc` extraction excluded from the compute timer.

Writes verified receipt to `data/benchmark_results.json`.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import pathlib
import platform
import statistics
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np
from rdrobust import rdrobust as rdr

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
ARM64_BIN = REPO_ROOT / "dist" / "rdrobust_arm64"
C_SCALAR_BIN = REPO_ROOT / "build" / "rdrobust_c"
C_SIMD_BIN = REPO_ROOT / "build" / "rdrobust_c_simd"

MAGIC_OUT = 0x524452424F555431
KERNEL_NAMES = {0: "tri", 1: "epa", 2: "uni"}
VCE_NAMES = {0: "hc2", 1: "hc3", 2: "nn", 3: "hc0", 4: "hc1"}

ABS_TOL = 1e-11
REL_TOL = 1e-10


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _spread_stats(vals: list[float]) -> dict[str, float]:
    s = sorted(vals)
    q1 = float(np.percentile(s, 25))
    q3 = float(np.percentile(s, 75))
    return {
        "median": float(statistics.median(s)),
        "min": float(s[0]),
        "max": float(s[-1]),
        "iqr": float(q3 - q1),
    }


def read_input_queries(bin_path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, list[tuple]]:
    raw = bin_path.read_bytes()
    magic, n_obs, n_q, _repeats, x_off, y_off, q_off, _ = struct.unpack_from("<8Q", raw, 0)
    assert magic == 0x52445242494E3031
    x = np.frombuffer(raw, dtype="<f8", count=n_obs, offset=x_off).copy()
    y = np.frombuffer(raw, dtype="<f8", count=n_obs, offset=y_off).copy()
    queries = [struct.unpack_from("<5d3Q", raw, q_off + i * 64) for i in range(n_q)]
    return x, y, queries


def read_output_bin(path: pathlib.Path) -> dict:
    raw = path.read_bytes()
    magic, n_q, ticks, freq, _n_obs, repeats, _, _ = struct.unpack_from("<8Q", raw, 0)
    assert magic == MAGIC_OUT, f"Bad output magic: {hex(magic)}"
    arr = np.frombuffer(raw, dtype="<f8", offset=64).reshape(n_q, 8).copy()
    compute_ms = (ticks * 1e9 / freq) / 1e6 / max(repeats, 1)
    return {
        "n_queries": n_q,
        "ticks": ticks,
        "freq_hz": freq,
        "repeats": repeats,
        "compute_ms_per_pass": compute_ms,
        "results": arr,
    }


def run_interleaved_native(
    exes: dict[str, pathlib.Path],
    in_bin: pathlib.Path,
    inner_repeats: int = 1,
    trials: int = 9,
) -> dict[str, dict]:
    """Run interleaved timing trials across all native executables (rotating order each trial)."""
    names = list(exes.keys())
    e2e_samples: dict[str, list[float]] = {k: [] for k in names}
    comp_samples: dict[str, list[float]] = {k: [] for k in names}
    single_out: dict[str, dict] = {}

    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        out_p = td_p / "out.bin"

        # Warmup each binary once on single-repeat input
        for k in names:
            subprocess.run([str(exes[k]), str(in_bin), str(out_p)], check=True, stdout=subprocess.DEVNULL)
            single_out[k] = read_output_bin(out_p)

        # 1. Interleaved end-to-end wall-clock trials
        for t in range(trials):
            order = names[t % len(names) :] + names[: t % len(names)]
            for k in order:
                t0 = time.perf_counter_ns()
                subprocess.run([str(exes[k]), str(in_bin), str(out_p)], check=True, stdout=subprocess.DEVNULL)
                e2e_samples[k].append((time.perf_counter_ns() - t0) / 1e6)

        # 2. Interleaved compute-only trials (`cntvct_el0`) with inner_repeats
        rep_bin = td_p / "rep_in.bin"
        raw = bytearray(in_bin.read_bytes())
        struct.pack_into("<Q", raw, 24, inner_repeats)
        rep_bin.write_bytes(raw)

        for k in names:
            subprocess.run([str(exes[k]), str(rep_bin), str(out_p)], check=True, stdout=subprocess.DEVNULL)

        for t in range(trials):
            order = names[t % len(names) :] + names[: t % len(names)]
            for k in order:
                subprocess.run([str(exes[k]), str(rep_bin), str(out_p)], check=True, stdout=subprocess.DEVNULL)
                o = read_output_bin(out_p)
                comp_samples[k].append(o["compute_ms_per_pass"])

    return {
        k: {
            "compute": _spread_stats(comp_samples[k]),
            "e2e": _spread_stats(e2e_samples[k]),
            "freq_hz": single_out[k]["freq_hz"],
            "results": single_out[k]["results"],
        }
        for k in names
    }


def run_python_rdrobust(
    x: np.ndarray,
    y: np.ndarray,
    queries: list[tuple],
    trials: int = 5,
) -> tuple[np.ndarray, dict[str, float]]:
    """Run official Python `rdrobust` in-process using `perf_counter_ns`.

    Excludes pandas `.iloc` result extraction from the timed compute loop:
    results are unpacked from returned objects after timing completes.
    """
    n_q = len(queries)
    # Pre-decode query tuples outside timed loop
    decoded = [
        (
            c,
            hl if hl == hr else [hl, hr],
            bl if bl == br else [bl, br],
            KERNEL_NAMES[k_id],
            VCE_NAMES[v_id],
            int(nnm),
        )
        for (c, hl, hr, bl, br, k_id, v_id, nnm) in queries
    ]

    # Warmup (untimed) + collect result objects for parity extraction
    first_objs = [
        rdr(y, x, c=c, p=1, q=2, h=h_arg, b=b_arg, kernel=k_name, vce=v_name, nnmatch=nnm)
        for (c, h_arg, b_arg, k_name, v_name, nnm) in decoded
    ]
    out = np.empty((n_q, 8), dtype=np.float64)
    for i, r in enumerate(first_objs):
        out[i, 0] = float(r.coef.iloc[0, 0])
        out[i, 1] = float(r.coef.iloc[1, 0])
        out[i, 2] = float(r.se.iloc[0, 0])
        out[i, 3] = float(r.se.iloc[2, 0])
        out[i, 4] = float(r.z.iloc[0, 0])
        out[i, 5] = float(r.z.iloc[2, 0])
        out[i, 6] = float(r.N_h[0])
        out[i, 7] = float(r.N_h[1])

    times_ms: list[float] = []
    for _ in range(trials):
        t0 = time.perf_counter_ns()
        for c, h_arg, b_arg, k_name, v_name, nnm in decoded:
            rdr(y, x, c=c, p=1, q=2, h=h_arg, b=b_arg, kernel=k_name, vce=v_name, nnmatch=nnm)
        times_ms.append((time.perf_counter_ns() - t0) / 1e6)

    return out, _spread_stats(times_ms)


def run_python_e2e_subprocess(bin_path: pathlib.Path, trials: int = 5) -> dict[str, float]:
    """Measure end-to-end wall-clock of a fresh Python process loading RDRBIN01, running rdrobust,
    and writing matching RDRBOUT1 binary output to disk (matching native binary I/O)."""
    with tempfile.TemporaryDirectory() as td:
        out_p = pathlib.Path(td) / "py_out.bin"
        script = f"""
import struct, time, numpy as np
from rdrobust import rdrobust as rdr
raw = open({str(bin_path)!r}, 'rb').read()
_, n_obs, n_q, _, x_off, y_off, q_off, _ = struct.unpack_from('<8Q', raw, 0)
x = np.frombuffer(raw, dtype='<f8', count=n_obs, offset=x_off)
y = np.frombuffer(raw, dtype='<f8', count=n_obs, offset=y_off)
km = {{0:'tri', 1:'epa', 2:'uni'}}
vm = {{0:'hc2', 1:'hc3', 2:'nn', 3:'hc0', 4:'hc1'}}
out = np.empty((n_q, 8), dtype='<f8')
t0 = time.perf_counter_ns()
for i in range(n_q):
    c, hl, hr, bl, br, k, v, nnm = struct.unpack_from('<5d3Q', raw, q_off + i*64)
    r = rdr(y, x, c=c, p=1, q=2, h=hl if hl == hr else [hl, hr], b=bl if bl == br else [bl, br], kernel=km[k], vce=vm[v], nnmatch=int(nnm))
    out[i] = [float(r.coef.iloc[0,0]), float(r.coef.iloc[1,0]), float(r.se.iloc[0,0]), float(r.se.iloc[2,0]), float(r.z.iloc[0,0]), float(r.z.iloc[2,0]), float(r.N_h[0]), float(r.N_h[1])]
elapsed = time.perf_counter_ns() - t0
hdr = struct.pack('<8Q', 0x524452424F555431, n_q, elapsed, 1000000000, n_obs, 1, 0, 0)
with open({str(out_p)!r}, 'wb') as f:
    f.write(hdr + out.tobytes())
"""
        # warmup
        subprocess.run([sys.executable, "-c", script], check=True)
        times: list[float] = []
        for _ in range(trials):
            t0 = time.perf_counter_ns()
            subprocess.run([sys.executable, "-c", script], check=True)
            times.append((time.perf_counter_ns() - t0) / 1e6)
    return _spread_stats(times)


def parity_metrics(a: np.ndarray, ref: np.ndarray) -> dict:
    diff = np.abs(a - ref)
    max_abs = float(np.max(diff))
    denom = np.maximum(np.abs(ref), 1e-15)
    max_rel = float(np.max(diff / denom))
    cols = ["tau_conv", "tau_bc", "se_conv", "se_rb", "z_conv", "z_rb", "n_eff_l", "n_eff_r"]
    per_col_abs = {col: float(np.max(diff[:, i])) for i, col in enumerate(cols)}
    return {
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "per_col_max_abs_err": per_col_abs,
    }


def _machine_info() -> dict[str, str]:
    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    clang_v = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()
    rdr_v = importlib.metadata.version("rdrobust")
    return {
        "chip": chip,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "clang_version": clang_v,
        "rdrobust_version": rdr_v,
    }


def main() -> None:
    assert ARM64_BIN.exists(), f"Missing {ARM64_BIN}"
    assert C_SCALAR_BIN.exists(), f"Missing {C_SCALAR_BIN}"
    assert C_SIMD_BIN.exists(), f"Missing {C_SIMD_BIN}"

    otool_out = subprocess.check_output(["otool", "-tvj", str(ARM64_BIN)], text=True)
    text_lines = [ln for ln in otool_out.splitlines() if "\t" in ln]
    neon_opcodes = [
        ln for ln in text_lines
        if any(op in ln for op in (".2d", "faddp", "fmla", "fmls", "fcmge", "fmax.2d", "fabs.2d", "dup.2d"))
    ]

    native_exes = {
        "arm64": ARM64_BIN,
        "c_simd": C_SIMD_BIN,
        "c_scalar": C_SCALAR_BIN,
    }

    workloads = [
        ("single_nn", DATA_DIR / "senate_single_nn.bin", 2000, 7),
        ("single_hc2", DATA_DIR / "senate_single_hc2.bin", 2000, 7),
        ("grid_15_kernel_vce", DATA_DIR / "senate_kernel_vce_15.bin", 200, 7),
        ("bw_sweep_200_hc2", DATA_DIR / "senate_bw_sweep_200_hc2.bin", 50, 5),
        ("bw_sweep_200_nn", DATA_DIR / "senate_bw_sweep_200_nn.bin", 25, 5),
        ("cutoff_grid_200_hc2", DATA_DIR / "senate_placebo_sweep_200_hc2.bin", 50, 5),
        ("full_sweep_401_hc2", DATA_DIR / "senate_full_sweep_401_hc2.bin", 30, 5),
        ("full_sweep_401_nn", DATA_DIR / "senate_full_sweep_401_nn.bin", 20, 5),
    ]

    bench_rows = {}
    overall_max_abs_vs_py = 0.0
    overall_max_rel_vs_py = 0.0
    overall_max_abs_vs_c_scalar = 0.0
    overall_max_abs_vs_c_simd = 0.0
    total_query_evaluations = 0
    distinct_specs: set[tuple] = set()

    for name, bin_path, inner_rep, py_trials in workloads:
        x, y, queries = read_input_queries(bin_path)
        total_query_evaluations += len(queries)
        for q in queries:
            distinct_specs.add((len(x), q))

        nat = run_interleaved_native(native_exes, bin_path, inner_repeats=inner_rep, trials=9)
        arm = nat["arm64"]
        c_simd = nat["c_simd"]
        c_scalar = nat["c_scalar"]

        py_arr, py_comp_stats = run_python_rdrobust(x, y, queries, trials=py_trials)

        py_e2e_stats = None
        if name in ("single_nn", "single_hc2", "full_sweep_401_hc2", "full_sweep_401_nn"):
            py_e2e_stats = run_python_e2e_subprocess(bin_path, trials=5)

        p_vs_py = parity_metrics(arm["results"], py_arr)
        p_vs_c_scalar = parity_metrics(arm["results"], c_scalar["results"])
        p_vs_c_simd = parity_metrics(arm["results"], c_simd["results"])

        overall_max_abs_vs_py = max(overall_max_abs_vs_py, p_vs_py["max_abs_err"])
        overall_max_rel_vs_py = max(overall_max_rel_vs_py, p_vs_py["max_rel_err"])
        overall_max_abs_vs_c_scalar = max(overall_max_abs_vs_c_scalar, p_vs_c_scalar["max_abs_err"])
        overall_max_abs_vs_c_simd = max(overall_max_abs_vs_c_simd, p_vs_c_simd["max_abs_err"])

        arm_ms = arm["compute"]["median"]
        csimd_ms = c_simd["compute"]["median"]
        cscal_ms = c_scalar["compute"]["median"]
        py_ms = py_comp_stats["median"]

        speedup_vs_c_simd = csimd_ms / arm_ms
        speedup_vs_c_scalar = cscal_ms / arm_ms
        speedup_vs_py_comp = py_ms / arm_ms
        speedup_vs_py_e2e = (
            py_e2e_stats["median"] / arm["e2e"]["median"] if py_e2e_stats is not None else None
        )

        bench_rows[name] = {
            "n_queries": len(queries),
            "arm64_compute_ms": arm_ms,
            "c_simd_compute_ms": csimd_ms,
            "c_scalar_compute_ms": cscal_ms,
            "python_rdrobust_compute_ms": py_ms,
            "compute_spread_ms": {
                "arm64": arm["compute"],
                "c_simd": c_simd["compute"],
                "c_scalar": c_scalar["compute"],
                "python_rdrobust": py_comp_stats,
            },
            "arm64_e2e_ms": arm["e2e"]["median"],
            "c_simd_e2e_ms": c_simd["e2e"]["median"],
            "c_scalar_e2e_ms": c_scalar["e2e"]["median"],
            "python_rdrobust_e2e_ms": py_e2e_stats["median"] if py_e2e_stats else None,
            "e2e_spread_ms": {
                "arm64": arm["e2e"],
                "c_simd": c_simd["e2e"],
                "c_scalar": c_scalar["e2e"],
                "python_rdrobust": py_e2e_stats,
            },
            "speedup_compute_vs_c_simd": speedup_vs_c_simd,
            "speedup_compute_vs_c_scalar": speedup_vs_c_scalar,
            "speedup_compute_vs_python": speedup_vs_py_comp,
            "speedup_e2e_vs_python": speedup_vs_py_e2e,
            "throughput_specs_per_sec_arm64": len(queries) / (arm_ms / 1e3),
            "throughput_specs_per_sec_c_simd": len(queries) / (csimd_ms / 1e3),
            "throughput_specs_per_sec_c_scalar": len(queries) / (cscal_ms / 1e3),
            "throughput_specs_per_sec_python": len(queries) / (py_ms / 1e3),
            "parity_vs_rdrobust": p_vs_py,
            "parity_vs_c_simd": p_vs_c_simd,
            "parity_vs_c_scalar": p_vs_c_scalar,
        }

        print(
            f"{name:22s} ({len(queries):3d}q) | "
            f"ARM={arm_ms:7.4f}ms | C-SIMD={csimd_ms:7.4f}ms ({speedup_vs_c_simd:.2f}x) | "
            f"C-Scal={cscal_ms:7.4f}ms ({speedup_vs_c_scalar:.2f}x) | "
            f"Py={py_ms:8.2f}ms ({speedup_vs_py_comp:6.1f}x) | "
            f"err={p_vs_py['max_abs_err']:.2e}"
        )

    # Clean non-crossing Cattaneo-Idrobo-Titiunik placebo falsification checks
    clean_placebos = {}
    for key, fname in (
        ("left_control_subsample", "senate_clean_placebo_left_nn.bin"),
        ("right_treated_subsample", "senate_clean_placebo_right_nn.bin"),
    ):
        bp = DATA_DIR / fname
        xp, yp, qp = read_input_queries(bp)
        nat_p = run_interleaved_native(native_exes, bp, inner_repeats=1, trials=1)
        py_p, _ = run_python_rdrobust(xp, yp, qp, trials=1)
        pm = parity_metrics(nat_p["arm64"]["results"], py_p)
        overall_max_abs_vs_py = max(overall_max_abs_vs_py, pm["max_abs_err"])
        overall_max_rel_vs_py = max(overall_max_rel_vs_py, pm["max_rel_err"])
        row = nat_p["arm64"]["results"][0]
        clean_placebos[key] = {
            "file": fname,
            "n_subsample": len(xp),
            "c": float(qp[0][0]),
            "h": float(qp[0][1]),
            "b": float(qp[0][3]),
            "tau_conv": float(row[0]),
            "tau_bc": float(row[1]),
            "se_conv": float(row[2]),
            "se_rb": float(row[3]),
            "z_conv": float(row[4]),
            "z_rb": float(row[5]),
            "n_eff_l": int(row[6]),
            "n_eff_r": int(row[7]),
            "max_abs_err_vs_rdrobust": pm["max_abs_err"],
        }

    # Extract canonical estimates & sweep arrays for plotting
    single_nn_arm = run_interleaved_native({"arm64": ARM64_BIN}, DATA_DIR / "senate_single_nn.bin", 1, 1)["arm64"]["results"][0]
    single_hc2_arm = run_interleaved_native({"arm64": ARM64_BIN}, DATA_DIR / "senate_single_hc2.bin", 1, 1)["arm64"]["results"][0]
    bw_arm = run_interleaved_native({"arm64": ARM64_BIN}, DATA_DIR / "senate_bw_sweep_200_hc2.bin", 1, 1)["arm64"]["results"]
    pl_arm = run_interleaved_native({"arm64": ARM64_BIN}, DATA_DIR / "senate_placebo_sweep_200_hc2.bin", 1, 1)["arm64"]["results"]
    _, _, bw_q = read_input_queries(DATA_DIR / "senate_bw_sweep_200_hc2.bin")
    _, _, pl_q = read_input_queries(DATA_DIR / "senate_placebo_sweep_200_hc2.bin")

    # Dynamically compute parity class (never hardcoded)
    passed_class_a = (overall_max_abs_vs_py <= ABS_TOL) and (overall_max_rel_vs_py <= REL_TOL)
    parity_class_label = (
        f"Class A (tolerance-verified <= {ABS_TOL:.0e} abs and <= {REL_TOL:.0e} rel)"
        if passed_class_a
        else "FAIL"
    )

    py_speedups = [r["speedup_compute_vs_python"] for r in bench_rows.values()]
    e2e_speedups = [r["speedup_e2e_vs_python"] for r in bench_rows.values() if r["speedup_e2e_vs_python"] is not None]

    receipt = {
        "machine": _machine_info(),
        "timing_methodology": {
            "native_compute_timer": "ARM64 CNTVCT_EL0 / CNTFRQ_EL0 hardware counter (interleaved trials, n=9)",
            "python_compute_timer": "Python time.perf_counter_ns (in-process, n=5..7, pandas .iloc extraction excluded from timed loop)",
            "e2e_timer": "Python time.perf_counter_ns around fresh subprocess (spawn + read RDRBIN01 + compute + write RDRBOUT1)",
            "c_flags_scalar": "clang -O3 -mcpu=native -Wall -Wextra -lm",
            "c_flags_simd": "clang -O3 -mcpu=native -Wall -Wextra -lm (with #pragma clang loop vectorize(enable) vectorize_width(2), no -ffast-math)",
        },
        "binary": {
            "path": "dist/rdrobust_arm64",
            "total_bytes": ARM64_BIN.stat().st_size,
            "instruction_count": len(text_lines),
            "neon_opcode_count": len(neon_opcodes),
            "sha256": sha256_file(ARM64_BIN),
            "c_scalar_sha256": sha256_file(C_SCALAR_BIN),
            "c_simd_sha256": sha256_file(C_SIMD_BIN),
            "parity_class": parity_class_label,
        },
        "summary": {
            "total_query_evaluations": total_query_evaluations,
            "distinct_specifications": len(distinct_specs),
            "min_speedup_compute_vs_python": float(min(py_speedups)),
            "max_speedup_compute_vs_python": float(max(py_speedups)),
            "min_speedup_e2e_vs_python": float(min(e2e_speedups)),
            "max_speedup_e2e_vs_python": float(max(e2e_speedups)),
        },
        "canonical_senate_estimates": {
            "nn_default": {
                "tau_conv": float(single_nn_arm[0]),
                "tau_bc": float(single_nn_arm[1]),
                "se_conv": float(single_nn_arm[2]),
                "se_rb": float(single_nn_arm[3]),
                "z_conv": float(single_nn_arm[4]),
                "z_rb": float(single_nn_arm[5]),
                "n_eff_l": int(single_nn_arm[6]),
                "n_eff_r": int(single_nn_arm[7]),
            },
            "hc2": {
                "tau_conv": float(single_hc2_arm[0]),
                "tau_bc": float(single_hc2_arm[1]),
                "se_conv": float(single_hc2_arm[2]),
                "se_rb": float(single_hc2_arm[3]),
                "z_conv": float(single_hc2_arm[4]),
                "z_rb": float(single_hc2_arm[5]),
                "n_eff_l": int(single_hc2_arm[6]),
                "n_eff_r": int(single_hc2_arm[7]),
            },
        },
        "clean_noncrossing_placebos": clean_placebos,
        "overall_parity": {
            "parity_class": "Class A" if passed_class_a else "FAIL",
            "abs_tol": ABS_TOL,
            "rel_tol": REL_TOL,
            "max_abs_err_vs_rdrobust": overall_max_abs_vs_py,
            "max_rel_err_vs_rdrobust": overall_max_rel_vs_py,
            "max_abs_err_vs_c_simd": overall_max_abs_vs_c_simd,
            "max_abs_err_vs_c_scalar": overall_max_abs_vs_c_scalar,
        },
        "workloads": bench_rows,
        "plot_series": {
            "bw_h": [float(q[1]) for q in bw_q],
            "bw_tau_conv": [float(v) for v in bw_arm[:, 0]],
            "bw_tau_bc": [float(v) for v in bw_arm[:, 1]],
            "bw_se_rb": [float(v) for v in bw_arm[:, 3]],
            "cutoff_grid_c": [float(q[0]) for q in pl_q],
            "cutoff_grid_tau_bc": [float(v) for v in pl_arm[:, 1]],
            "cutoff_grid_se_rb": [float(v) for v in pl_arm[:, 3]],
        },
    }
    out_json = DATA_DIR / "benchmark_results.json"
    out_json.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\nSaved verified benchmark receipt to {out_json}")
    print(
        f"OVERALL PARITY across {total_query_evaluations:,} query evaluations ({len(distinct_specs)} distinct specs): "
        f"max_abs_err vs rdrobust = {overall_max_abs_vs_py:.3e}, "
        f"max_rel_err = {overall_max_rel_vs_py:.3e}, "
        f"Py speedup = {min(py_speedups):.1f}x-{max(py_speedups):.1f}x, "
        f"NEON opcodes = {len(neon_opcodes)}"
    )


if __name__ == "__main__":
    main()
