"""Prepare primary-source US Senate RD binary datasets and manifest.

Source:
  Cattaneo, M. D., Frandsen, B., and R. Titiunik (2015).
  "Randomization Inference in the Regression Discontinuity Design: An Application
  to the Study of Party Advantages in the U.S. Senate."
  Journal of Causal Inference 3(1): 1-24.
  Primary CSV from official rdpackages/rdrobust repository.

Binary input format (`RDRBIN01`, 16-byte aligned for ARM64 NEON 128-bit loads):
  Header (64 bytes = 8 x uint64):
    [0] magic     = 0x52445242494E3031 ("RDRBIN01" LE)
    [1] n_obs     = N complete sorted (X, Y) observations
    [2] n_queries = Q RD specifications
    [3] repeats   = R compute-loop repetitions (for accurate monotonic timing)
    [4] x_offset  = byte offset to double X[N_pad]
    [5] y_offset  = byte offset to double Y[N_pad]
    [6] q_offset  = byte offset to Query[Q]
    [7] reserved  = 0
  X array: double[N_pad] sorted ascending (N_pad = even >= N, padded with +1e300)
  Y array: double[N_pad] aligned to X (padded with 0.0)
  Query[Q]: each 64 bytes:
    double c, h_l, h_r, b_l, b_r;
    uint64 kernel (0=tri, 1=epa, 2=uni);
    uint64 vce    (0=hc2, 1=hc3, 2=nn, 3=hc0, 4=hc1);
    uint64 nnmatch (default 3);
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import struct

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_CSV = DATA_DIR / "rdrobust_RDsenate.csv"

MAGIC_IN = 0x52445242494E3031

# Canonical CCT MSE-optimal bandwidths from rdrobust(vote, margin, c=0)
# (p=1, q=2, kernel='tri', bwselect='mserd', vce='nn')
CANONICAL_H = 17.754398192685279
CANONICAL_B = 28.028088587700314
CANONICAL_RHO = CANONICAL_H / CANONICAL_B

SOURCE_URL = (
    "https://raw.githubusercontent.com/rdpackages/rdrobust/main/"
    "Python/rdrobust/src/rdrobust/data/rdrobust_RDsenate.csv"
)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_input_bin(
    out_path: pathlib.Path,
    x_sorted: np.ndarray,
    y_sorted: np.ndarray,
    queries: list[tuple[float, float, float, float, float, int, int, int]],
    repeats: int = 1,
) -> dict:
    n_obs = len(x_sorted)
    n_pad = n_obs + (n_obs & 1)
    x_pad = np.empty(n_pad, dtype="<f8")
    y_pad = np.empty(n_pad, dtype="<f8")
    x_pad[:n_obs] = x_sorted
    y_pad[:n_obs] = y_sorted
    if n_pad > n_obs:
        x_pad[n_obs:] = 1e300
        y_pad[n_obs:] = 0.0

    x_offset = 64
    y_offset = x_offset + n_pad * 8
    q_offset = y_offset + n_pad * 8
    assert x_offset % 16 == 0 and y_offset % 16 == 0 and q_offset % 16 == 0

    hdr = struct.pack(
        "<8Q",
        MAGIC_IN,
        n_obs,
        len(queries),
        repeats,
        x_offset,
        y_offset,
        q_offset,
        0,
    )
    q_bytes = b"".join(
        struct.pack("<5d3Q", c, hl, hr, bl, br, kern, vce, nnm)
        for (c, hl, hr, bl, br, kern, vce, nnm) in queries
    )
    blob = hdr + x_pad.tobytes() + y_pad.tobytes() + q_bytes
    out_path.write_bytes(blob)
    return {
        "file": out_path.name,
        "bytes": len(blob),
        "n_obs": n_obs,
        "n_queries": len(queries),
        "repeats": repeats,
        "sha256": sha256_file(out_path),
    }


def main() -> None:
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"Primary dataset missing: {RAW_CSV}")

    df = pd.read_csv(RAW_CSV)
    total_rows = len(df)
    mask = df["margin"].notna() & df["vote"].notna()
    x_raw = df.loc[mask, "margin"].to_numpy(dtype=np.float64)
    y_raw = df.loc[mask, "vote"].to_numpy(dtype=np.float64)
    # Stable ascending sort on running variable (matching rdrobust)
    order = np.argsort(x_raw, kind="mergesort")
    x = x_raw[order]
    y = y_raw[order]

    n_left = int(np.sum(x < 0.0))
    n_right = int(np.sum(x >= 0.0))

    artifacts = {}

    # 1. Single canonical US Senate RD (NN default & HC2)
    artifacts["senate_single_nn"] = pack_input_bin(
        DATA_DIR / "senate_single_nn.bin",
        x,
        y,
        [(0.0, CANONICAL_H, CANONICAL_H, CANONICAL_B, CANONICAL_B, 0, 2, 3)],
        repeats=1,
    )
    artifacts["senate_single_hc2"] = pack_input_bin(
        DATA_DIR / "senate_single_hc2.bin",
        x,
        y,
        [(0.0, CANONICAL_H, CANONICAL_H, CANONICAL_B, CANONICAL_B, 0, 0, 3)],
        repeats=1,
    )

    # 2. All 15 (kernel x vce) combinations on canonical US Senate RD
    grid15 = []
    for k_id in (0, 1, 2):  # tri, epa, uni
        for vce_id in (2, 3, 4, 0, 1):  # nn, hc0, hc1, hc2, hc3
            grid15.append((0.0, CANONICAL_H, CANONICAL_H, CANONICAL_B, CANONICAL_B, k_id, vce_id, 3))
    artifacts["senate_kernel_vce_15"] = pack_input_bin(
        DATA_DIR / "senate_kernel_vce_15.bin", x, y, grid15, repeats=1
    )

    # 3. 200-bandwidth sensitivity sweep (h in [5.0, 55.0], keeping rho = h/b = canonical)
    hs = np.linspace(5.0, 55.0, 200)
    bw_hc2 = [(0.0, float(h), float(h), float(h / CANONICAL_RHO), float(h / CANONICAL_RHO), 0, 0, 3) for h in hs]
    bw_nn = [(0.0, float(h), float(h), float(h / CANONICAL_RHO), float(h / CANONICAL_RHO), 0, 2, 3) for h in hs]
    artifacts["senate_bw_sweep_200_hc2"] = pack_input_bin(
        DATA_DIR / "senate_bw_sweep_200_hc2.bin", x, y, bw_hc2, repeats=1
    )
    artifacts["senate_bw_sweep_200_nn"] = pack_input_bin(
        DATA_DIR / "senate_bw_sweep_200_nn.bin", x, y, bw_nn, repeats=1
    )

    # 4. 200-placebo cutoff sweep (c in [-25.0, +25.0], fixed canonical h, b)
    cs = np.linspace(-25.0, 25.0, 200)
    pl_hc2 = [(float(c), CANONICAL_H, CANONICAL_H, CANONICAL_B, CANONICAL_B, 0, 0, 3) for c in cs]
    artifacts["senate_placebo_sweep_200_hc2"] = pack_input_bin(
        DATA_DIR / "senate_placebo_sweep_200_hc2.bin", x, y, pl_hc2, repeats=1
    )

    # 5. Combined 401-spec battery (1 canonical + 200 bandwidth + 200 placebo)
    full_401 = [(0.0, CANONICAL_H, CANONICAL_H, CANONICAL_B, CANONICAL_B, 0, 0, 3)] + bw_hc2 + pl_hc2
    artifacts["senate_full_sweep_401_hc2"] = pack_input_bin(
        DATA_DIR / "senate_full_sweep_401_hc2.bin", x, y, full_401, repeats=1
    )
    full_401_nn = (
        [(0.0, CANONICAL_H, CANONICAL_H, CANONICAL_B, CANONICAL_B, 0, 2, 3)]
        + bw_nn
        + [(float(c), CANONICAL_H, CANONICAL_H, CANONICAL_B, CANONICAL_B, 0, 2, 3) for c in cs]
    )
    artifacts["senate_full_sweep_401_nn"] = pack_input_bin(
        DATA_DIR / "senate_full_sweep_401_nn.bin", x, y, full_401_nn, repeats=1
    )

    manifest = {
        "dataset": "rdrobust_RDsenate",
        "description": (
            "U.S. Senate incumbency advantage RD dataset (1914-2010): Democratic vote margin at "
            "election t (running variable `margin`) and Democratic vote share at election t+2 (outcome `vote`)."
        ),
        "primary_source_url": SOURCE_URL,
        "citations": [
            "Cattaneo, M. D., Frandsen, B., and R. Titiunik (2015). Randomization Inference in the Regression Discontinuity Design: An Application to the Study of Party Advantages in the U.S. Senate. Journal of Causal Inference 3(1): 1-24.",
            "Calonico, S., Cattaneo, M. D., and R. Titiunik (2014). Robust Nonparametric Confidence Intervals for Regression-Discontinuity Designs. Econometrica 82(6): 2295-2326.",
        ],
        "raw_csv": {
            "file": RAW_CSV.name,
            "bytes": RAW_CSV.stat().st_size,
            "total_rows": total_rows,
            "complete_cases_margin_vote": len(x),
            "missing_vote_rows": total_rows - len(x),
            "left_obs_margin_lt_0": n_left,
            "right_obs_margin_ge_0": n_right,
            "year_min": int(df["year"].min()),
            "year_max": int(df["year"].max()),
            "sha256": sha256_file(RAW_CSV),
        },
        "canonical_cct_mserd_tri": {
            "c": 0.0,
            "h": CANONICAL_H,
            "b": CANONICAL_B,
            "rho": CANONICAL_RHO,
            "p": 1,
            "q": 2,
            "kernel": "triangular",
        },
        "packed_binaries": artifacts,
    }
    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {len(artifacts)} binary inputs and data/manifest.json ({len(x)} complete obs).")


if __name__ == "__main__":
    main()
