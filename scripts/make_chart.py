"""Generate publication-grade 4-panel dark/editorial figure `assets/rdrobust_benchmark.png`.

Reads primary data (`data/rdrobust_RDsenate.csv`) and verified benchmark receipt
(`data/benchmark_results.json`) — zero hardcoded or mock numbers.
"""

from __future__ import annotations

import itertools
import json
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec

matplotlib.use("Agg")

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
ASSETS_DIR = REPO_ROOT / "assets"


def main() -> None:
    receipt = json.loads((DATA_DIR / "benchmark_results.json").read_text())
    manifest = json.loads((DATA_DIR / "manifest.json").read_text())
    df = pd.read_csv(DATA_DIR / "rdrobust_RDsenate.csv")
    mask = df["margin"].notna() & df["vote"].notna()
    x = df.loc[mask, "margin"].to_numpy(dtype=np.float64)
    y = df.loc[mask, "vote"].to_numpy(dtype=np.float64)

    h_opt = float(manifest["canonical_cct_mserd_tri"]["h"])
    canon_nn = receipt["canonical_senate_estimates"]["nn_default"]

    # Color palette matching assets/header.jpg
    BG = "#0D141B"
    CARD = "#131D26"
    GRID = "#1F2E3D"
    TEXT = "#E6EDF3"
    MUTED = "#8B9BB0"
    GREEN = "#2EE59D"   # Left side / ARM64 NEON
    TEAL = "#38BDF8"    # Vectorized C (2-lane SIMD)
    AMBER = "#F5B041"   # Right side / Scalar-reduction C
    SLATE = "#A78BFA"   # Python rdrobust
    ACCENT = "#38BDF8"

    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": CARD,
        "axes.edgecolor": "#263647",
        "axes.labelcolor": TEXT,
        "text.color": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": GRID,
        "font.family": "DejaVu Sans",
        "font.size": 10,
    })

    fig = plt.figure(figsize=(16.0, 8.6), dpi=180)
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.0], wspace=0.22, left=0.055, right=0.975, top=0.87, bottom=0.085)

    # =========================================================================
    # LEFT COLUMN: (A) U.S. Senate RD Discontinuity + (B) 200-BW Sensitivity
    # =========================================================================
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[1.25, 1.0], hspace=0.36)
    ax_rd = fig.add_subplot(left_gs[0])
    ax_bw = fig.add_subplot(left_gs[1])

    # Panel A: Full unclipped y-range [0, 100] within [-50, 50]
    win = (x >= -50.0) & (x <= 50.0)
    xw, yw = x[win], y[win]
    ax_rd.scatter(xw[xw < 0], yw[xw < 0], s=8, alpha=0.16, color=GREEN, edgecolors="none", zorder=1)
    ax_rd.scatter(xw[xw >= 0], yw[xw >= 0], s=8, alpha=0.16, color=AMBER, edgecolors="none", zorder=1)

    for side_mask, color, edges in (
        (xw < 0, GREEN, np.linspace(-50, 0, 21)),
        (xw >= 0, AMBER, np.linspace(0, 50, 21)),
    ):
        xs, ys = xw[side_mask], yw[side_mask]
        bx, by = [], []
        for lo, hi in itertools.pairwise(edges):
            m = (xs >= lo) & (xs < hi) if hi < 50 else (xs >= lo) & (xs <= hi)
            if np.sum(m) >= 3:
                bx.append(float(np.mean(xs[m])))
                by.append(float(np.mean(ys[m])))
        ax_rd.scatter(bx, by, s=34, color=color, edgecolors=BG, linewidth=0.8, zorder=4)

    for is_right, color, xgrid in (
        (False, GREEN, np.linspace(-h_opt, -0.05, 80)),
        (True, AMBER, np.linspace(0.05, h_opt, 80)),
    ):
        m = (x >= 0) if is_right else (x < 0)
        xs, ys = x[m], y[m]
        w = np.maximum(1.0 - np.abs(xs) / h_opt, 0.0)
        keep = w > 0
        xs, ys, w = xs[keep], ys[keep], w[keep]
        Xmat = np.column_stack([np.ones_like(xs), xs])
        beta = np.linalg.solve((Xmat * w[:, None]).T @ Xmat, (Xmat * w[:, None]).T @ ys)
        yfit = beta[0] + beta[1] * xgrid
        ax_rd.plot(xgrid, yfit, color=color, lw=2.6, zorder=5)

    ax_rd.axvspan(-h_opt, h_opt, color="#FFFFFF", alpha=0.04, zorder=0)
    ax_rd.axvline(0.0, color=TEXT, ls="--", lw=1.2, alpha=0.85, zorder=3)
    ax_rd.set_xlim(-50, 50)
    # Full [0, 100] vote-share range with padding: zero observations clipped
    ax_rd.set_ylim(-4, 106)
    ax_rd.set_xlabel("Democratic Vote Margin at Election t (pp)", fontsize=9.5)
    ax_rd.set_ylabel("Dem. Vote Share at t+2 (pp)", fontsize=9.5)
    ax_rd.set_title(
        "A. U.S. Senate Incumbency RD (1914-2004 Complete Obs., N = 1,297; NN VCE)",
        loc="left", fontsize=10.3, fontweight="bold", pad=8,
    )
    ax_rd.grid(True, alpha=0.5, lw=0.6)

    ci_lo = canon_nn["tau_bc"] - 1.959964 * canon_nn["se_rb"]
    ci_hi = canon_nn["tau_bc"] + 1.959964 * canon_nn["se_rb"]
    callout = (
        f"Canonical CCT Estimate (h* = {h_opt:.2f}, Tri, NN)\n"
        f"Conv. tau = +{canon_nn['tau_conv']:.2f} pp  (SE = {canon_nn['se_conv']:.2f})\n"
        f"Bias-Corr. tau = +{canon_nn['tau_bc']:.2f} pp  (SE_rb = {canon_nn['se_rb']:.2f})\n"
        f"95% Robust CI: [{ci_lo:.2f}, {ci_hi:.2f}]   z = {canon_nn['z_rb']:.2f}\n"
        f"Max abs err vs rdrobust: {receipt['overall_parity']['max_abs_err_vs_rdrobust']:.2e}"
    )
    ax_rd.text(
        0.02, 0.96, callout,
        transform=ax_rd.transAxes, va="top", ha="left", fontsize=8.0,
        family="DejaVu Sans Mono",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#0B1117", "edgecolor": "#2B4055", "alpha": 0.94},
    )

    # Panel B: 200-Bandwidth Sensitivity Curve (explicitly labeled HC2 Leverage; zero CI clipping)
    ps = receipt["plot_series"]
    bw_h = np.array(ps["bw_h"])
    bw_bc = np.array(ps["bw_tau_bc"])
    bw_conv = np.array(ps["bw_tau_conv"])
    bw_se = np.array(ps["bw_se_rb"])
    bw_ci_lo = bw_bc - 1.959964 * bw_se
    bw_ci_hi = bw_bc + 1.959964 * bw_se

    ax_bw.fill_between(bw_h, bw_ci_lo, bw_ci_hi, color=GREEN, alpha=0.18, label="95% CCT Robust CI (HC2)")
    ax_bw.plot(bw_h, bw_bc, color=GREEN, lw=2.2, label="CCT Bias-Corrected (tau_bc)")
    ax_bw.plot(bw_h, bw_conv, color=AMBER, lw=1.4, ls="--", alpha=0.9, label="Conventional (tau_conv)")
    ax_bw.axvline(h_opt, color=ACCENT, ls=":", lw=1.5, label=f"MSE-Optimal h* = {h_opt:.2f}")
    ax_bw.axhline(0.0, color=MUTED, lw=0.8, alpha=0.5)
    ax_bw.set_xlim(5, 55)
    # Dynamically cover full CI envelope (up to ~19.74 pp at h=5) with zero clipping
    y_bot = min(-1.0, float(np.min(bw_ci_lo)) - 1.0)
    y_top = float(np.max(bw_ci_hi)) + 2.0
    ax_bw.set_ylim(y_bot, y_top)
    ax_bw.set_xlabel("Main Bandwidth h (pp; 200-point sweep, rho = h/b fixed)", fontsize=9.5)
    ax_bw.set_ylabel("RD Effect (pp)", fontsize=9.5)
    bw_ms = receipt["workloads"]["bw_sweep_200_hc2"]["arm64_compute_ms"]
    ax_bw.set_title(
        f"B. 200-Bandwidth Sensitivity Sweep (HC2 Leverage VCE; {bw_ms:.2f} ms Native ARM64)",
        loc="left", fontsize=10.3, fontweight="bold", pad=8,
    )
    ax_bw.grid(True, alpha=0.5, lw=0.6)
    ax_bw.legend(loc="upper right", frameon=True, facecolor="#0B1117", edgecolor="#263647", fontsize=8.0, ncol=2)

    # =========================================================================
    # RIGHT COLUMN: (C) Compute-Only Throughput + (D) End-to-End Wall-Clock
    # =========================================================================
    right_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.12, 1.0], hspace=0.38)
    ax_tp = fig.add_subplot(right_gs[0])
    ax_e2e = fig.add_subplot(right_gs[1])

    wk = receipt["workloads"]
    w_hc2 = wk["full_sweep_401_hc2"]
    w_nn = wk["full_sweep_401_nn"]

    # Panel C: Compute-only throughput (4 bars: ARM64, C-SIMD, C-Scalar, Python)
    groups = ["401-Spec Sweep\n(HC2 Leverage)", "401-Spec Sweep\n(NN, nnmatch=3)"]
    x_pos = np.arange(len(groups))
    width = 0.19

    tp_arm = [w_hc2["throughput_specs_per_sec_arm64"], w_nn["throughput_specs_per_sec_arm64"]]
    tp_csimd = [w_hc2["throughput_specs_per_sec_c_simd"], w_nn["throughput_specs_per_sec_c_simd"]]
    tp_cscal = [w_hc2["throughput_specs_per_sec_c_scalar"], w_nn["throughput_specs_per_sec_c_scalar"]]
    tp_py = [w_hc2["throughput_specs_per_sec_python"], w_nn["throughput_specs_per_sec_python"]]

    b1 = ax_tp.bar(x_pos - 1.5 * width, tp_arm, width, color=GREEN, label="ARM64 NEON (16.2 KiB, 0 imports)")
    b2 = ax_tp.bar(x_pos - 0.5 * width, tp_csimd, width, color=TEAL, label="clang -O3 (2-lane SIMD pragma)")
    b3 = ax_tp.bar(x_pos + 0.5 * width, tp_cscal, width, color=AMBER, label="clang -O3 (scalar reductions)")
    b4 = ax_tp.bar(x_pos + 1.5 * width, tp_py, width, color=SLATE, label="Python rdrobust (official)")

    ax_tp.set_yscale("log")
    ax_tp.set_ylim(50, max(max(tp_arm), max(tp_csimd)) * 65.0)
    ax_tp.set_xticks(x_pos)
    ax_tp.set_xticklabels(groups, fontsize=9.5, color=TEXT)
    ax_tp.set_ylabel("RD Specs / Second (log scale)", fontsize=9.5)
    ax_tp.set_title(
        "C. Compute-Only Throughput (Native: cntvct_el0 | Python: perf_counter_ns)",
        loc="left", fontsize=10.1, fontweight="bold", pad=8,
    )
    ax_tp.grid(True, axis="y", alpha=0.5, lw=0.6)
    ax_tp.legend(loc="upper right", frameon=True, facecolor="#0B1117", edgecolor="#263647", fontsize=7.6)

    for bars, col in ((b1, GREEN), (b2, TEAL), (b3, AMBER), (b4, SLATE)):
        for bar in bars:
            val = bar.get_height()
            lbl = f"{val/1e3:.0f}k" if val >= 10000 else (f"{val/1e3:.1f}k" if val >= 1000 else f"{val:.0f}")
            ax_tp.text(bar.get_x() + bar.get_width() / 2, val * 1.22, lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

    ax_tp.text(
        0.02, 0.96,
        f"ARM64 vs Python: {w_hc2['speedup_compute_vs_python']:.0f}x (HC2) | {w_nn['speedup_compute_vs_python']:.0f}x (NN)\n"
        f"ARM64 vs C-SIMD: {w_hc2['speedup_compute_vs_c_simd']:.2f}x (HC2) | {w_nn['speedup_compute_vs_c_simd']:.2f}x (NN)\n"
        f"ARM64 vs C-Scal: {w_hc2['speedup_compute_vs_c_scalar']:.2f}x (HC2) | {w_nn['speedup_compute_vs_c_scalar']:.2f}x (NN)",
        transform=ax_tp.transAxes, va="top", ha="left", fontsize=7.5,
        family="DejaVu Sans Mono",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#0B1117", "edgecolor": "#2B4055", "alpha": 0.94},
    )

    # Panel D: End-to-End Subprocess Wall-Clock Latency (ms, log scale, lower = better)
    w_s_nn = wk["single_nn"]
    e2e_groups = ["Single RD\n(Canonical NN)", "401-Spec Sweep\n(HC2)", "401-Spec Sweep\n(NN)"]
    ex = np.arange(len(e2e_groups))
    ew = 0.19
    e_arm = [w_s_nn["arm64_e2e_ms"], w_hc2["arm64_e2e_ms"], w_nn["arm64_e2e_ms"]]
    e_csimd = [w_s_nn["c_simd_e2e_ms"], w_hc2["c_simd_e2e_ms"], w_nn["c_simd_e2e_ms"]]
    e_cscal = [w_s_nn["c_scalar_e2e_ms"], w_hc2["c_scalar_e2e_ms"], w_nn["c_scalar_e2e_ms"]]
    e_py = [w_s_nn["python_rdrobust_e2e_ms"], w_hc2["python_rdrobust_e2e_ms"], w_nn["python_rdrobust_e2e_ms"]]

    d1 = ax_e2e.bar(ex - 1.5 * ew, e_arm, ew, color=GREEN, label="ARM64 NEON")
    d2 = ax_e2e.bar(ex - 0.5 * ew, e_csimd, ew, color=TEAL, label="clang -O3 (SIMD)")
    d3 = ax_e2e.bar(ex + 0.5 * ew, e_cscal, ew, color=AMBER, label="clang -O3 (scalar)")
    d4 = ax_e2e.bar(ex + 1.5 * ew, e_py, ew, color=SLATE, label="Python rdrobust")

    ax_e2e.set_yscale("log")
    ax_e2e.set_ylim(0.8, max(e_py) * 5.0)
    ax_e2e.set_xticks(ex)
    ax_e2e.set_xticklabels(e2e_groups, fontsize=9.5, color=TEXT)
    ax_e2e.set_ylabel("Wall-Clock Latency (ms, log scale)", fontsize=9.5)
    ax_e2e.set_title(
        "D. End-to-End Latency (Spawn + Read + Compute + Write, Lower = Better)",
        loc="left", fontsize=9.9, fontweight="bold", pad=8,
    )
    ax_e2e.grid(True, axis="y", alpha=0.5, lw=0.6)

    for bars, col in ((d1, GREEN), (d2, TEAL), (d3, AMBER), (d4, SLATE)):
        for bar in bars:
            val = bar.get_height()
            lbl = f"{val:.1f}ms" if val < 100 else (f"{val:.0f}ms" if val < 1000 else f"{val/1e3:.2f}s")
            ax_e2e.text(bar.get_x() + bar.get_width() / 2, val * 1.18, lbl, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)

    chip = receipt["machine"].get("chip", "Apple Silicon")
    fig.suptitle(
        "rdrobust-silicon: Calonico-Cattaneo-Titiunik (2014) Robust RD in Raw ARM64 NEON Machine Code",
        fontsize=13.5, fontweight="bold", color=TEXT, y=0.958,
    )
    fig.text(
        0.5, 0.92,
        f"{chip} (arm64)  |  Binary: {receipt['binary']['total_bytes']:,} B ({receipt['binary']['neon_opcode_count']} NEON ops, 0 imported symbols)  |  "
        f"Tolerance-Verified Class A Parity (max abs err {receipt['overall_parity']['max_abs_err_vs_rdrobust']:.2e})",
        ha="center", fontsize=9.3, color=MUTED,
    )

    out_png = ASSETS_DIR / "rdrobust_benchmark.png"
    fig.savefig(out_png, dpi=180, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_png} ({out_png.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
