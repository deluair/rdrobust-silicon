"""Exact Class A numerical parity tests: ARM64 NEON vs clang -O3 vs live Python rdrobust."""

from __future__ import annotations

import pathlib
import struct
import subprocess
import tempfile

import numpy as np
from rdrobust import rdrobust as rdr

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
ARM64_BIN = REPO_ROOT / "dist" / "rdrobust_arm64"
C_BIN = REPO_ROOT / "build" / "rdrobust_c"

MAGIC_IN = 0x52445242494E3031
MAGIC_OUT = 0x524452424F555431
KERNEL_NAMES = {0: "tri", 1: "epa", 2: "uni"}
VCE_NAMES = {0: "hc2", 1: "hc3", 2: "nn", 3: "hc0", 4: "hc1"}

ABS_TOL = 1e-11
REL_TOL = 1e-10


def _read_input(bin_path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, list[tuple]]:
    raw = bin_path.read_bytes()
    magic, n_obs, n_q, _, x_off, y_off, q_off, _ = struct.unpack_from("<8Q", raw, 0)
    assert magic == MAGIC_IN
    x = np.frombuffer(raw, dtype="<f8", count=n_obs, offset=x_off).copy()
    y = np.frombuffer(raw, dtype="<f8", count=n_obs, offset=y_off).copy()
    queries = [struct.unpack_from("<5d3Q", raw, q_off + i * 64) for i in range(n_q)]
    return x, y, queries


def _run_bin(exe: pathlib.Path, bin_path: pathlib.Path) -> tuple[np.ndarray, str]:
    with tempfile.TemporaryDirectory() as td:
        out_p = pathlib.Path(td) / "out.bin"
        proc = subprocess.run([str(exe), str(bin_path), str(out_p)], capture_output=True, text=True, check=True)
        raw = out_p.read_bytes()
    magic, n_q, ticks, freq, _, _, _, _ = struct.unpack_from("<8Q", raw, 0)
    assert magic == MAGIC_OUT
    assert ticks > 0 and freq > 0
    arr = np.frombuffer(raw, dtype="<f8", offset=64).reshape(n_q, 8).copy()
    return arr, proc.stdout


def _assert_class_a_parity(got: np.ndarray, ref: np.ndarray, label: str) -> None:
    assert got.shape == ref.shape, f"{label}: shape mismatch {got.shape} vs {ref.shape}"
    abs_err = np.abs(got - ref)
    rel_err = abs_err / np.maximum(np.abs(ref), 1e-15)
    max_abs = float(np.max(abs_err))
    max_rel = float(np.max(rel_err))
    # Strict conjunction (`and`, never `or`) on BOTH absolute and relative errors
    assert (max_abs <= ABS_TOL) and (max_rel <= REL_TOL), (
        f"{label}: parity failed: max_abs={max_abs:.3e} (tol {ABS_TOL}), "
        f"max_rel={max_rel:.3e} (tol {REL_TOL})"
    )
    # Effective sample counts (columns 6 and 7) must be exact integers
    assert np.array_equal(got[:, 6:8], ref[:, 6:8]), f"{label}: effective N_h mismatch"


def _eval_python_rdrobust(x: np.ndarray, y: np.ndarray, queries: list[tuple]) -> np.ndarray:
    out = np.empty((len(queries), 8), dtype=np.float64)
    for i, (c, hl, hr, bl, br, k_id, v_id, nnm) in enumerate(queries):
        r = rdr(
            y,
            x,
            c=c,
            p=1,
            q=2,
            h=hl if hl == hr else [hl, hr],
            b=bl if bl == br else [bl, br],
            kernel=KERNEL_NAMES[k_id],
            vce=VCE_NAMES[v_id],
            nnmatch=int(nnm),
        )
        out[i] = [
            float(r.coef.iloc[0, 0]),
            float(r.coef.iloc[1, 0]),
            float(r.se.iloc[0, 0]),
            float(r.se.iloc[2, 0]),
            float(r.z.iloc[0, 0]),
            float(r.z.iloc[2, 0]),
            float(r.N_h[0]),
            float(r.N_h[1]),
        ]
    return out


def test_single_canonical_us_senate_nn_and_hc2() -> None:
    for fname in ("senate_single_nn.bin", "senate_single_hc2.bin"):
        bin_p = DATA_DIR / fname
        x, y, queries = _read_input(bin_p)
        arm, stdout = _run_bin(ARM64_BIN, bin_p)
        c_arr, _ = _run_bin(C_BIN, bin_p)
        py_arr = _eval_python_rdrobust(x, y, queries)

        _assert_class_a_parity(arm, py_arr, f"{fname} ARM64 vs rdrobust")
        _assert_class_a_parity(arm, c_arr, f"{fname} ARM64 vs C-O3")
        assert "tau_conv=" in stdout and "compute_ns=" in stdout


def test_all_15_kernel_vce_combinations() -> None:
    bin_p = DATA_DIR / "senate_kernel_vce_15.bin"
    x, y, queries = _read_input(bin_p)
    arm, _ = _run_bin(ARM64_BIN, bin_p)
    c_arr, _ = _run_bin(C_BIN, bin_p)
    py_arr = _eval_python_rdrobust(x, y, queries)

    _assert_class_a_parity(arm, py_arr, "15-grid ARM64 vs rdrobust")
    _assert_class_a_parity(arm, c_arr, "15-grid ARM64 vs C-O3")


def test_bandwidth_sweep_200_hc2_and_nn() -> None:
    for fname in ("senate_bw_sweep_200_hc2.bin", "senate_bw_sweep_200_nn.bin"):
        bin_p = DATA_DIR / fname
        x, y, queries = _read_input(bin_p)
        arm, _ = _run_bin(ARM64_BIN, bin_p)
        c_arr, _ = _run_bin(C_BIN, bin_p)

        # Full 200-point exact check against C baseline
        _assert_class_a_parity(arm, c_arr, f"{fname} ARM64 vs C-O3")

        # Exact check against live Python rdrobust on strided 25-point grid covering full [5, 55] span
        idx = list(range(0, len(queries), 8)) + [len(queries) - 1]
        py_sub = _eval_python_rdrobust(x, y, [queries[i] for i in idx])
        _assert_class_a_parity(arm[idx], py_sub, f"{fname} ARM64 vs rdrobust (26-pt span)")


def test_placebo_cutoff_sweep_200_hc2() -> None:
    bin_p = DATA_DIR / "senate_placebo_sweep_200_hc2.bin"
    x, y, queries = _read_input(bin_p)
    arm, _ = _run_bin(ARM64_BIN, bin_p)
    c_arr, _ = _run_bin(C_BIN, bin_p)

    _assert_class_a_parity(arm, c_arr, "placebo-200 ARM64 vs C-O3")

    idx = list(range(0, len(queries), 8)) + [len(queries) - 1]
    py_sub = _eval_python_rdrobust(x, y, [queries[i] for i in idx])
    _assert_class_a_parity(arm[idx], py_sub, "placebo-200 ARM64 vs rdrobust (26-pt span)")
