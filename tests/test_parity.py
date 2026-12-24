"""Class A numerical parity, singularity, edge-case, and binary bounds-validation tests.

Verifies `dist/rdrobust_arm64`, `build/rdrobust_c` (scalar reductions), and
`build/rdrobust_c_simd` (2-lane SIMD pragma) against live Python `rdrobust`.
"""

from __future__ import annotations

import pathlib
import struct
import subprocess
import sys
import tempfile

import numpy as np
from rdrobust import rdrobust as rdr

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.prepare_data import pack_input_bin

DATA_DIR = REPO_ROOT / "data"
ARM64_BIN = REPO_ROOT / "dist" / "rdrobust_arm64"
C_SCALAR_BIN = REPO_ROOT / "build" / "rdrobust_c"
C_SIMD_BIN = REPO_ROOT / "build" / "rdrobust_c_simd"
ALL_BINS = (ARM64_BIN, C_SCALAR_BIN, C_SIMD_BIN)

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
    assert freq > 0
    if n_q > 0:
        assert ticks > 0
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
        py_arr = _eval_python_rdrobust(x, y, queries)
        for exe in ALL_BINS:
            arr, stdout = _run_bin(exe, bin_p)
            _assert_class_a_parity(arr, py_arr, f"{fname} {exe.name} vs rdrobust")
            assert "tau_conv=" in stdout and "compute_ns=" in stdout


def test_all_15_kernel_vce_combinations() -> None:
    bin_p = DATA_DIR / "senate_kernel_vce_15.bin"
    x, y, queries = _read_input(bin_p)
    py_arr = _eval_python_rdrobust(x, y, queries)
    for exe in ALL_BINS:
        arr, _ = _run_bin(exe, bin_p)
        _assert_class_a_parity(arr, py_arr, f"15-grid {exe.name} vs rdrobust")


def test_full_401_spec_batteries_all_points_vs_rdrobust() -> None:
    """Full 100% parity check (all 401 queries, zero sampling) on BOTH 401-spec batteries."""
    for fname in ("senate_full_sweep_401_hc2.bin", "senate_full_sweep_401_nn.bin"):
        bin_p = DATA_DIR / fname
        x, y, queries = _read_input(bin_p)
        assert len(queries) == 401
        py_arr = _eval_python_rdrobust(x, y, queries)
        for exe in ALL_BINS:
            arr, _ = _run_bin(exe, bin_p)
            _assert_class_a_parity(arr, py_arr, f"{fname} (all 401q) {exe.name} vs rdrobust")


def test_clean_noncrossing_placebo_falsification() -> None:
    """Verify genuine Cattaneo-Idrobo-Titiunik non-crossing subsample placebos."""
    for fname in ("senate_clean_placebo_left_nn.bin", "senate_clean_placebo_right_nn.bin"):
        bin_p = DATA_DIR / fname
        x, y, queries = _read_input(bin_p)
        # Confirm strictly one-sided (never crosses c = 0)
        if "left" in fname:
            assert np.all(x < 0.0)
        else:
            assert np.all(x >= 0.0)
        py_arr = _eval_python_rdrobust(x, y, queries)
        for exe in ALL_BINS:
            arr, _ = _run_bin(exe, bin_p)
            _assert_class_a_parity(arr, py_arr, f"{fname} {exe.name} vs rdrobust")


def test_asymmetric_bandwidths_h_ge_b_and_nnmatch_variants() -> None:
    """Test asymmetric h_l!=h_r, b_l!=b_r, h==b, h>b, and nnmatch in {1, 5, 7}."""
    x, y, _ = _read_input(DATA_DIR / "senate_single_nn.bin")
    edge_queries = [
        (0.0, 12.0, 22.0, 20.0, 30.0, 0, 0, 3),   # asymmetric tri hc2
        (0.0, 12.0, 22.0, 20.0, 30.0, 0, 2, 5),   # asymmetric tri nnmatch=5
        (0.0, 14.0, 24.0, 19.0, 32.0, 1, 2, 1),   # asymmetric epa nnmatch=1
        (0.0, 16.0, 19.0, 22.0, 27.0, 2, 2, 7),   # asymmetric uni nnmatch=7
        (0.0, 18.0, 18.0, 18.0, 18.0, 0, 4, 3),   # h == b tri hc1
        (0.0, 25.0, 18.0, 18.0, 18.0, 0, 0, 3),   # h_l > b_l tri hc2
        (0.0, 25.0, 25.0, 18.0, 18.0, 0, 0, 3),   # h > b tri hc2
        (0.0, 25.0, 25.0, 18.0, 18.0, 0, 4, 3),   # h > b tri hc1
        (0.0, 25.0, 25.0, 18.0, 18.0, 0, 2, 5),   # h > b tri nnmatch=5
        (0.0, 25.0, 25.0, 18.0, 18.0, 1, 1, 3),   # h > b epa hc3
        (0.0, 25.0, 25.0, 18.0, 18.0, 2, 3, 3),   # h > b uni hc0
    ]
    py_arr = _eval_python_rdrobust(x, y, edge_queries)
    with tempfile.TemporaryDirectory() as td:
        inp = pathlib.Path(td) / "edge_cases.bin"
        pack_input_bin(inp, x, y, edge_queries, repeats=1)
        for exe in ALL_BINS:
            arr, _ = _run_bin(exe, inp)
            _assert_class_a_parity(arr, py_arr, f"edge-cases {exe.name} vs rdrobust")


def test_singular_and_degenerate_inputs_emit_nan_never_zero() -> None:
    """Singular/degenerate regressions must emit explicit NaN in binary AND literal `nan` on stdout."""
    x, y, _ = _read_input(DATA_DIR / "senate_single_nn.bin")

    # 1. Narrow bandwidth h = b = 0.001 on real Senate data (zero support around c = 0)
    with tempfile.TemporaryDirectory() as td:
        inp = pathlib.Path(td) / "narrow.bin"
        pack_input_bin(inp, x, y, [(0.0, 0.001, 0.001, 0.001, 0.001, 0, 0, 3)], repeats=1)
        for exe in ALL_BINS:
            arr, stdout = _run_bin(exe, inp)
            assert np.all(np.isnan(arr[0, :6])), f"{exe.name}: expected NaN estimates on h=b=0.001, got {arr[0]}"
            assert arr[0, 6] == 0.0 and arr[0, 7] == 0.0
            assert "tau_bc=nan" in stdout and "tau_conv=nan" in stdout, f"{exe.name}: bad stdout:\n{stdout}"
            assert "-0.000000000000000" not in stdout, f"{exe.name}: printed misleading -0.0 for NaN!"

        # 2. Invalid/non-positive bandwidths, NaN bandwidth, HC1 df=0 (n_h=2), collinear X (only 2 unique x per side)
        deg_queries = [
            (0.0, 0.0, 10.0, 10.0, 10.0, 0, 0, 3),         # h_l == 0
            (0.0, -5.0, 10.0, 10.0, 10.0, 0, 0, 3),        # negative h_l
            (0.0, 10.0, 10.0, float("nan"), 10.0, 0, 0, 3), # NaN b_l
            (0.0, 10.0, 10.0, float("inf"), 10.0, 0, 0, 3), # +Inf b_l
            (float("nan"), 10.0, 10.0, 15.0, 15.0, 0, 0, 3), # NaN c
        ]
        inp2 = pathlib.Path(td) / "deg_bw.bin"
        pack_input_bin(inp2, x, y, deg_queries, repeats=1)
        for exe in ALL_BINS:
            arr, stdout = _run_bin(exe, inp2)
            assert np.all(np.isnan(arr[:, :6])), f"{exe.name}: expected NaN for all degenerate queries"
            assert "tau_bc=nan" in stdout and "-0.000000000000000" not in stdout

        # 3. Collinear design (only 2 distinct X values per side => rank-deficient quadratic G_q)
        x_col = np.array([-2.0, -2.0, -1.0, -1.0, 1.0, 1.0, 2.0, 2.0], dtype=np.float64)
        y_col = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float64)
        inp3 = pathlib.Path(td) / "collinear.bin"
        pack_input_bin(inp3, x_col, y_col, [(0.0, 5.0, 5.0, 5.0, 5.0, 0, 0, 3)], repeats=1)
        for exe in ALL_BINS:
            arr, stdout = _run_bin(exe, inp3)
            assert np.all(np.isnan(arr[0, :6])), f"{exe.name}: collinear quadratic did not produce NaN: {arr[0]}"
            assert "tau_bc=nan" in stdout

        # 4. HC1 with n_h == 2 (would divide by n_h - 2 == 0 without guard)
        x_hc1 = np.array([-4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        y_hc1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float64)
        inp4 = pathlib.Path(td) / "hc1_df0.bin"
        pack_input_bin(inp4, x_hc1, y_hc1, [(0.0, 2.5, 2.5, 5.0, 5.0, 0, 4, 3)], repeats=1)
        for exe in ALL_BINS:
            arr, stdout = _run_bin(exe, inp4)
            assert np.all(np.isnan(arr[0, :6])), f"{exe.name}: HC1 n_h=2 did not produce NaN: {arr[0]}"
            assert arr[0, 6] == 2.0 and arr[0, 7] == 2.0


def test_malformed_truncated_headers_and_zero_queries() -> None:
    """Truncated/malformed headers and invalid enum codes exit cleanly non-zero; n_queries==0 exits 0."""
    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        out_p = td_p / "out.bin"

        bad_cases: list[tuple[str, bytes]] = [
            ("truncated_32b", b"\x00" * 32),
            ("bad_magic", struct.pack("<8Q", 0xDEADBEEF, 0, 0, 1, 64, 64, 64, 0)),
            ("n_obs_oob", struct.pack("<8Q", MAGIC_IN, 10000, 0, 1, 64, 64, 64, 0)),
            ("x_off_oob", struct.pack("<8Q", MAGIC_IN, 4, 0, 1, 1024, 64, 64, 0) + b"\x00" * 64),
            ("y_off_under_64", struct.pack("<8Q", MAGIC_IN, 2, 0, 1, 64, 16, 80, 0) + b"\x00" * 64),
            ("n_queries_overflow", struct.pack("<8Q", MAGIC_IN, 0, (1 << 62), 1, 64, 64, 64, 0)),
            ("q_off_oob", struct.pack("<8Q", MAGIC_IN, 0, 2, 1, 64, 64, 128, 0) + b"\x00" * 128),
            (
                "bad_kernel_3",
                struct.pack("<8Q", MAGIC_IN, 0, 1, 1, 64, 64, 64, 0)
                + struct.pack("<5d3Q", 0.0, 10.0, 10.0, 15.0, 15.0, 3, 0, 3),
            ),
            (
                "bad_vce_5",
                struct.pack("<8Q", MAGIC_IN, 0, 1, 1, 64, 64, 64, 0)
                + struct.pack("<5d3Q", 0.0, 10.0, 10.0, 15.0, 15.0, 0, 5, 3),
            ),
            (
                "bad_nnmatch_0",
                struct.pack("<8Q", MAGIC_IN, 0, 1, 1, 64, 64, 64, 0)
                + struct.pack("<5d3Q", 0.0, 10.0, 10.0, 15.0, 15.0, 0, 2, 0),
            ),
        ]

        for label, payload in bad_cases:
            bp = td_p / f"{label}.bin"
            bp.write_bytes(payload)
            for exe in ALL_BINS:
                proc = subprocess.run([str(exe), str(bp), str(out_p)], check=False, capture_output=True, text=True)
                assert proc.returncode > 0, (
                    f"{exe.name} on {label}: expected clean positive exit code, got {proc.returncode}"
                )

        # Valid n_queries == 0 must succeed cleanly and NEVER read results[0]
        zero_q = td_p / "zero_q.bin"
        zero_q.write_bytes(struct.pack("<8Q", MAGIC_IN, 0, 0, 1, 64, 64, 64, 0))
        for exe in ALL_BINS:
            arr, stdout = _run_bin(exe, zero_q)
            assert arr.shape == (0, 8)
            assert "n_queries=0" in stdout
            assert "tau_conv=" not in stdout
