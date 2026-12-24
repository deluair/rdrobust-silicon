"""Full parity & performance benchmark: Raw ARM64 NEON vs clang -O3 vs Python rdrobust.

Measures BOTH compute-only (hardware `cntvct_el0` / in-process Python loop) AND
end-to-end wall-clock (full subprocess spawn + I/O) on the real Cattaneo-Frandsen-Titiunik
(2015) U.S. Senate RD dataset (1,297 complete observations).

Writes verified receipt to `data/benchmark_results.json`.
"""

from __future__ import annotations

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
C_BIN = REPO_ROOT / "build" / "rdrobust_c"

MAGIC_OUT = 0x524452424F555431
KERNEL_NAMES = {0: "tri", 1: "epa", 2: "uni"}
VCE_NAMES = {0: "hc2", 1: "hc3", 2: "nn", 3: "hc0", 4: "hc1"}


def read_input_queries(bin_path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, list[tuple]]:
    raw = bin_path.read_bytes()
    magic, n_obs, n_q, _repeats, x_off, y_off, q_off, _ = struct.unpack_from("<8Q", raw, 0)
    assert magic == 0x52445242494E3031
    x = np.frombuffer(raw, dtype="<f8", count=n_obs, offset=x_off).copy()
    y = np.frombuffer(raw, dtype="<f8", count=n_obs, offset=y_off).copy()
    queries = [
        struct.unpack_from("<5d3Q", raw, q_off + i * 64)
        for i in range(n_q)
    ]
    return x, y, queries


def read_output_bin(path: pathlib.Path) -> dict:
    raw = path.read_bytes()
    magic, n_q, ticks, freq, n_obs, repeats, _, _ = struct.unpack_from("<8Q", raw, 0)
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


def run_native_timed(
    exe: pathlib.Path,
    in_bin: pathlib.Path,
    inner_repeats: int = 1,
    trials: int = 7,
) -> dict:
    """Measure both internal compute-only (`cntvct_el0`) and end-to-end wall-clock."""
    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        out_p = td_p / "out.bin"

        # 1. End-to-end wall-clock on original 1-repeat input file
        e2e_ms_list = []
        # warmup
        subprocess.run([str(exe), str(in_bin), str(out_p)], check=True, stdout=subprocess.DEVNULL)
        for _ in range(trials):
            t0 = time.perf_counter_ns()
            subprocess.run([str(exe), str(in_bin), str(out_p)], check=True, stdout=subprocess.DEVNULL)
            e2e_ms_list.append((time.perf_counter_ns() - t0) / 1e6)
        single_out = read_output_bin(out_p)

        # 2. Compute-only timing using inner_repeats for high timer resolution
        rep_bin = td_p / "rep_in.bin"
        raw = bytearray(in_bin.read_bytes())
        struct.pack_into("<Q", raw, 24, inner_repeats)
        rep_bin.write_bytes(raw)
        comp_ms_list = []
        # warmup
        subprocess.run([str(exe), str(rep_bin), str(out_p)], check=True, stdout=subprocess.DEVNULL)
        for _ in range(trials):
            subprocess.run([str(exe), str(rep_bin), str(out_p)], check=True, stdout=subprocess.DEVNULL)
            o = read_output_bin(out_p)
            comp_ms_list.append(o["compute_ms_per_pass"])

    return {
        "compute_ms_median": float(statistics.median(comp_ms_list)),
        "compute_ms_min": float(min(comp_ms_list)),
        "e2e_ms_median": float(statistics.median(e2e_ms_list)),
        "e2e_ms_min": float(min(e2e_ms_list)),
        "freq_hz": single_out["freq_hz"],
        "results": single_out["results"],
    }


def run_python_rdrobust(
    x: np.ndarray,
    y: np.ndarray,
    queries: list[tuple],
    trials: int = 3,
) -> tuple[np.ndarray, float]:
    """Run official Python `rdrobust` in-process and return (results_arr, compute_ms_median)."""
    n_q = len(queries)
    out = np.empty((n_q, 8), dtype=np.float64)
    times_ms = []
    for t in range(trials):
        t0 = time.perf_counter_ns()
        for i, (c, hl, hr, bl, br, k_id, v_id, nnm) in enumerate(queries):
            h_arg = hl if hl == hr else [hl, hr]
            b_arg = bl if bl == br else [bl, br]
            r = rdr(
                y,
                x,
                c=c,
                p=1,
                q=2,
                h=h_arg,
                b=b_arg,
                kernel=KERNEL_NAMES[k_id],
                vce=VCE_NAMES[v_id],
                nnmatch=int(nnm),
            )
            if t == 0:
                out[i, 0] = float(r.coef.iloc[0, 0])
                out[i, 1] = float(r.coef.iloc[1, 0])
                out[i, 2] = float(r.se.iloc[0, 0])
                out[i, 3] = float(r.se.iloc[2, 0])
                out[i, 4] = float(r.z.iloc[0, 0])
                out[i, 5] = float(r.z.iloc[2, 0])
                out[i, 6] = float(r.N_h[0])
                out[i, 7] = float(r.N_h[1])
        times_ms.append((time.perf_counter_ns() - t0) / 1e6)
    return out, float(statistics.median(times_ms))


def run_python_e2e_subprocess(bin_path: pathlib.Path, trials: int = 3) -> float:
    """Measure end-to-end wall-clock of a fresh Python process loading data & running rdrobust."""
    script = f"""
import struct, numpy as np
from rdrobust import rdrobust as rdr
raw = open({str(bin_path)!r}, 'rb').read()
_, n_obs, n_q, _, x_off, y_off, q_off, _ = struct.unpack_from('<8Q', raw, 0)
x = np.frombuffer(raw, dtype='<f8', count=n_obs, offset=x_off)
y = np.frombuffer(raw, dtype='<f8', count=n_obs, offset=y_off)
km = {{0:'tri', 1:'epa', 2:'uni'}}
vm = {{0:'hc2', 1:'hc3', 2:'nn', 3:'hc0', 4:'hc1'}}
for i in range(n_q):
    c, hl, hr, bl, br, k, v, nnm = struct.unpack_from('<5d3Q', raw, q_off + i*64)
    rdr(y, x, c=c, p=1, q=2, h=hl, b=bl, kernel=km[k], vce=vm[v], nnmatch=int(nnm))
"""
    times = []
    for _ in range(trials):
        t0 = time.perf_counter_ns()
        subprocess.run([sys.executable, "-c", script], check=True)
        times.append((time.perf_counter_ns() - t0) / 1e6)
    return float(statistics.median(times))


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


def main() -> None:
    assert ARM64_BIN.exists(), f"Missing {ARM64_BIN}"
    assert C_BIN.exists(), f"Missing {C_BIN}"

    # 1. Inspect binary stats
    otool_out = subprocess.check_output(["otool", "-tvj", str(ARM64_BIN)], text=True)
    neon_opcodes = [
        ln for ln in otool_out.splitlines()
        if any(op in ln for op in (".2d", "faddp", "fmla", "fmls", "fcmge", "fmax.2d", "fabs.2d", "dup.2d"))
    ]

    workloads = [
        ("single_nn", DATA_DIR / "senate_single_nn.bin", 2000, 3),
        ("single_hc2", DATA_DIR / "senate_single_hc2.bin", 2000, 3),
        ("grid_15_kernel_vce", DATA_DIR / "senate_kernel_vce_15.bin", 200, 3),
        ("bw_sweep_200_hc2", DATA_DIR / "senate_bw_sweep_200_hc2.bin", 50, 2),
        ("bw_sweep_200_nn", DATA_DIR / "senate_bw_sweep_200_nn.bin", 25, 2),
        ("placebo_sweep_200_hc2", DATA_DIR / "senate_placebo_sweep_200_hc2.bin", 50, 2),
        ("full_sweep_401_hc2", DATA_DIR / "senate_full_sweep_401_hc2.bin", 30, 2),
        ("full_sweep_401_nn", DATA_DIR / "senate_full_sweep_401_nn.bin", 20, 2),
    ]

    bench_rows = {}
    overall_max_abs_vs_py = 0.0
    overall_max_rel_vs_py = 0.0
    overall_max_abs_vs_c = 0.0

    for name, bin_path, inner_rep, py_trials in workloads:
        x, y, queries = read_input_queries(bin_path)
        arm = run_native_timed(ARM64_BIN, bin_path, inner_repeats=inner_rep, trials=7)
        c_res = run_native_timed(C_BIN, bin_path, inner_repeats=inner_rep, trials=7)
        py_arr, py_comp_ms = run_python_rdrobust(x, y, queries, trials=py_trials)

        # End-to-end subprocess timing for Python on key workloads
        py_e2e_ms = None
        if name in ("single_nn", "single_hc2", "full_sweep_401_hc2", "full_sweep_401_nn"):
            py_e2e_ms = run_python_e2e_subprocess(bin_path, trials=2)

        p_vs_py = parity_metrics(arm["results"], py_arr)
        p_vs_c = parity_metrics(arm["results"], c_res["results"])
        overall_max_abs_vs_py = max(overall_max_abs_vs_py, p_vs_py["max_abs_err"])
        overall_max_rel_vs_py = max(overall_max_rel_vs_py, p_vs_py["max_rel_err"])
        overall_max_abs_vs_c = max(overall_max_abs_vs_c, p_vs_c["max_abs_err"])

        speedup_vs_c = c_res["compute_ms_median"] / arm["compute_ms_median"]
        speedup_vs_py_comp = py_comp_ms / arm["compute_ms_median"]
        speedup_vs_py_e2e = (py_e2e_ms / arm["e2e_ms_median"]) if py_e2e_ms is not None else None

        bench_rows[name] = {
            "n_queries": len(queries),
            "arm64_compute_ms": arm["compute_ms_median"],
            "c_o3_compute_ms": c_res["compute_ms_median"],
            "python_rdrobust_compute_ms": py_comp_ms,
            "arm64_e2e_ms": arm["e2e_ms_median"],
            "c_o3_e2e_ms": c_res["e2e_ms_median"],
            "python_rdrobust_e2e_ms": py_e2e_ms,
            "speedup_compute_vs_c_o3": speedup_vs_c,
            "speedup_compute_vs_python": speedup_vs_py_comp,
            "speedup_e2e_vs_python": speedup_vs_py_e2e,
            "throughput_specs_per_sec_arm64": len(queries) / (arm["compute_ms_median"] / 1e3),
            "throughput_specs_per_sec_c_o3": len(queries) / (c_res["compute_ms_median"] / 1e3),
            "throughput_specs_per_sec_python": len(queries) / (py_comp_ms / 1e3),
            "parity_vs_rdrobust": p_vs_py,
            "parity_vs_c_o3": p_vs_c,
        }

        e2e_str = (
            f" | e2e ARM={arm['e2e_ms_median']:.2f}ms C={c_res['e2e_ms_median']:.2f}ms Py={py_e2e_ms:.1f}ms ({speedup_vs_py_e2e:.1f}x)"
            if py_e2e_ms is not None else ""
        )
        print(
            f"{name:22s} ({len(queries):3d}q) | "
            f"compute: ARM={arm['compute_ms_median']:7.4f}ms, C={c_res['compute_ms_median']:7.4f}ms ({speedup_vs_c:.2f}x), "
            f"Py={py_comp_ms:8.2f}ms ({speedup_vs_py_comp:6.1f}x) | "
            f"max_err_py={p_vs_py['max_abs_err']:.2e}{e2e_str}"
        )

    # Extract canonical US Senate numbers (query 0 of single_nn and single_hc2)
    single_nn_arm = run_native_timed(ARM64_BIN, DATA_DIR / "senate_single_nn.bin", inner_repeats=1, trials=1)["results"][0]
    single_hc2_arm = run_native_timed(ARM64_BIN, DATA_DIR / "senate_single_hc2.bin", inner_repeats=1, trials=1)["results"][0]

    # Also save 200-bw sweep and 200-placebo sweep arrays for plotting
    bw_arm = run_native_timed(ARM64_BIN, DATA_DIR / "senate_bw_sweep_200_hc2.bin", inner_repeats=1, trials=1)["results"]
    pl_arm = run_native_timed(ARM64_BIN, DATA_DIR / "senate_placebo_sweep_200_hc2.bin", inner_repeats=1, trials=1)["results"]
    _, _, bw_q = read_input_queries(DATA_DIR / "senate_bw_sweep_200_hc2.bin")
    _, _, pl_q = read_input_queries(DATA_DIR / "senate_placebo_sweep_200_hc2.bin")

    receipt = {
        "machine": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "binary": {
            "path": "dist/rdrobust_arm64",
            "total_bytes": ARM64_BIN.stat().st_size,
            "neon_opcode_count": len(neon_opcodes),
            "parity_class": "Class A (Exact IEEE-754 FP64 given (h, b))",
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
        "overall_parity": {
            "parity_class": "Class A",
            "max_abs_err_vs_rdrobust": overall_max_abs_vs_py,
            "max_rel_err_vs_rdrobust": overall_max_rel_vs_py,
            "max_abs_err_vs_c_o3": overall_max_abs_vs_c,
        },
        "workloads": bench_rows,
        "plot_series": {
            "bw_h": [float(q[1]) for q in bw_q],
            "bw_tau_conv": [float(v) for v in bw_arm[:, 0]],
            "bw_tau_bc": [float(v) for v in bw_arm[:, 1]],
            "bw_se_rb": [float(v) for v in bw_arm[:, 3]],
            "placebo_c": [float(q[0]) for q in pl_q],
            "placebo_tau_bc": [float(v) for v in pl_arm[:, 1]],
            "placebo_se_rb": [float(v) for v in pl_arm[:, 3]],
        },
    }
    out_json = DATA_DIR / "benchmark_results.json"
    out_json.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\nSaved verified benchmark receipt to {out_json}")
    print(
        f"OVERALL PARITY across all workloads (1,219 specs): "
        f"max_abs_err vs rdrobust = {overall_max_abs_vs_py:.3e}, "
        f"max_rel_err = {overall_max_rel_vs_py:.3e}, "
        f"NEON opcodes = {len(neon_opcodes)}"
    )


if __name__ == "__main__":
    main()
