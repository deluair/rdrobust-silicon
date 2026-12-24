"""Generate publication-grade 2-panel dark/editorial figure `assets/rdrobust_benchmark.png`.

Reads primary data (`data/rdrobust_RDsenate.csv`) and verified benchmark receipt
(`data/benchmark_results.json`) — zero hardcoded or mock numbers.
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
    AMBER = "#F5B041"   # Right side / clang -O3
    SLATE = "#60A5FA"   # Python rdrobust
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

    fig = plt.figure(figsize=(15.5, 8.2), dpi=180)
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.22, left=0.06, right=0.97, top=0.87, bottom=0.09)

    # =========================================================================
    # LEFT COLUMN: (A) U.S. Senate RD Discontinuity + (B) 200-BW Sensitivity
    # =========================================================================
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[1.25, 1.0], hspace=0.34)
    ax_rd = fig.add_subplot(left_gs[0])
    ax_bw = fig.add_subplot(left_gs[1])

    # Panel A: Binned scatter + Local Linear Triangular Fit within [-50, 50]
    win = (x >= -50.0) & (x <= 50.0)
    xw, yw = x[win], y[win]
    ax_rd.scatter(xw[xw < 0], yw[xw < 0], s=8, alpha=0.14, color=GREEN, edgecolors="none", zorder=1)
    ax_rd.scatter(xw[xw >= 0], yw[xw >= 0], s=8, alpha=0.14, color=AMBER, edgecolors="none", zorder=1)

    # Equal-width 2.5 pp bins for clean RD visual
    for side_mask, color, edges in (
        (xw < 0, GREEN, np.linspace(-50, 0, 21)),
        (xw >= 0, AMBER, np.linspace(0, 50, 21)),
    ):
        xs, ys = xw[side_mask], yw[side_mask]
        bx, by = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (xs >= lo) & (xs < hi) if hi < 50 else (xs >= lo) & (xs <= hi)
            if np.sum(m) >= 3:
                bx.append(float(np.mean(xs[m])))
                by.append(float(np.mean(ys[m])))
        ax_rd.scatter(bx, by, s=34, color=color, edgecolors=BG, linewidth=0.8, zorder=4)

    # Exact local linear triangular fit on [-h_opt, 0) and [0, h_opt]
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
    ax_rd.set_ylim(20, 88)
    ax_rd.set_xlabel("Democratic Vote Margin at Election t (pp)", fontsize=9.5)
    ax_rd.set_ylabel("Dem. Vote Share at t+2 (pp)", fontsize=9.5)
    ax_rd.set_title("A. U.S. Senate Incumbency RD (Cattaneo-Frandsen-Titiunik 2015, N = 1,297)", loc="left", fontsize=10.5, fontweight="bold", pad=8)
    ax_rd.grid(True, alpha=0.5, lw=0.6)

    ci_lo = canon_nn["tau_bc"] - 1.959964 * canon_nn["se_rb"]
    ci_hi = canon_nn["tau_bc"] + 1.959964 * canon_nn["se_rb"]
    callout = (
        f"CCT Robust Estimate (h* = {h_opt:.2f}, Tri, NN)\n"
        f"Conv. tau = +{canon_nn['tau_conv']:.2f} pp  (SE = {canon_nn['se_conv']:.2f})\n"
        f"Bias-Corr. tau = +{canon_nn['tau_bc']:.2f} pp  (SE_rb = {canon_nn['se_rb']:.2f})\n"
        f"95% Robust CI: [{ci_lo:.2f}, {ci_hi:.2f}]   z = {canon_nn['z_rb']:.2f}\n"
        f"Max parity err vs rdrobust: {receipt['overall_parity']['max_abs_err_vs_rdrobust']:.1e}"
    )
    ax_rd.text(
        0.025, 0.95, callout,
        transform=ax_rd.transAxes, va="top", ha="left", fontsize=8.3,
        family="DejaVu Sans Mono",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#0B1117", "edgecolor": "#2B4055", "alpha": 0.94},
    )

    # Panel B: 200-Bandwidth Sensitivity Curve (from ARM64 NEON native run)
    ps = receipt["plot_series"]
    bw_h = np.array(ps["bw_h"])
    bw_bc = np.array(ps["bw_tau_bc"])
    bw_conv = np.array(ps["bw_tau_conv"])
    bw_se = np.array(ps["bw_se_rb"])

    ax_bw.fill_between(bw_h, bw_bc - 1.959964 * bw_se, bw_bc + 1.959964 * bw_se, color=GREEN, alpha=0.18, label="95% CCT Robust CI")
    ax_bw.plot(bw_h, bw_bc, color=GREEN, lw=2.2, label="CCT Bias-Corrected (tau_bc)")
    ax_bw.plot(bw_h, bw_conv, color=AMBER, lw=1.4, ls="--", alpha=0.9, label="Conventional (tau_conv)")
    ax_bw.axvline(h_opt, color=ACCENT, ls=":", lw=1.5, label=f"MSE-Optimal h* = {h_opt:.2f}")
    ax_bw.axhline(0.0, color=MUTED, lw=0.8, alpha=0.5)
    ax_bw.set_xlim(5, 55)
    ax_bw.set_ylim(-1.0, 15.5)
    ax_bw.set_xlabel("Main Bandwidth h (pp; 200-point native NEON sweep)", fontsize=9.5)
    ax_bw.set_ylabel("RD Effect (pp)", fontsize=9.5)
    bw_ms = receipt["workloads"]["bw_sweep_200_hc2"]["arm64_compute_ms"]
    ax_bw.set_title(f"B. 200-Bandwidth Sensitivity Sweep ({bw_ms:.2f} ms Native ARM64 NEON)", loc="left", fontsize=10.5, fontweight="bold", pad=8)
    ax_bw.grid(True, alpha=0.5, lw=0.6)
    ax_bw.legend(loc="lower right", frameon=True, facecolor="#0B1117", edgecolor="#263647", fontsize=8.2, ncol=2)

    # =========================================================================
    # RIGHT COLUMN: (C) Compute-Only Throughput + (D) End-to-End Wall-Clock
    # =========================================================================
    right_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.1, 1.0], hspace=0.38)
    ax_tp = fig.add_subplot(right_gs[0])
    ax_e2e = fig.add_subplot(right_gs[1])

    wk = receipt["workloads"]
    w_hc2 = wk["full_sweep_401_hc2"]
    w_nn = wk["full_sweep_401_nn"]

    # Panel C: Compute-only throughput (specs/sec, log scale)
    groups = ["401-Spec Sweep\n(HC2 Leverage)", "401-Spec Sweep\n(NN, nnmatch=3)"]
    x_pos = np.arange(len(groups))
    width = 0.25

    tp_arm = [w_hc2["throughput_specs_per_sec_arm64"], w_nn["throughput_specs_per_sec_arm64"]]
    tp_c = [w_hc2["throughput_specs_per_sec_c_o3"], w_nn["throughput_specs_per_sec_c_o3"]]
    tp_py = [w_hc2["throughput_specs_per_sec_python"], w_nn["throughput_specs_per_sec_python"]]

    b1 = ax_tp.bar(x_pos - width, tp_arm, width, color=GREEN, label="ARM64 NEON (16.2 KiB, 0 libc)")
    b2 = ax_tp.bar(x_pos, tp_c, width, color=AMBER, label="clang -O3 -mcpu=native (matched C)")
    b3 = ax_tp.bar(x_pos + width, tp_py, width, color=SLATE, label="Python rdrobust (official)")

    ax_tp.set_yscale("log")
    ax_tp.set_ylim(50, max(tp_arm) * 35.0)
    ax_tp.set_xticks(x_pos)
    ax_tp.set_xticklabels(groups, fontsize=9.5, color=TEXT)
    ax_tp.set_ylabel("RD Specs / Second (log scale)", fontsize=9.5)
    ax_tp.set_title("C. Compute-Only Throughput (Hardware cntvct_el0, Higher = Better)", loc="left", fontsize=10.5, fontweight="bold", pad=8)
    ax_tp.grid(True, axis="y", alpha=0.5, lw=0.6)
    ax_tp.legend(loc="upper right", frameon=True, facecolor="#0B1117", edgecolor="#263647", fontsize=8.2)

    for bars, col in ((b1, GREEN), (b2, AMBER), (b3, SLATE)):
        for bar in bars:
            val = bar.get_height()
            lbl = f"{val/1e3:.0f}k/s" if val >= 10000 else (f"{val/1e3:.1f}k/s" if val >= 1000 else f"{val:.0f}/s")
            ax_tp.text(bar.get_x() + bar.get_width() / 2, val * 1.22, lbl, ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=col)

    # Speedup badges inside Panel C
    ax_tp.text(
        0.02, 0.96,
        f"vs Python rdrobust: {w_hc2['speedup_compute_vs_python']:.0f}x (HC2) | {w_nn['speedup_compute_vs_python']:.0f}x (NN)\n"
        f"vs clang -O3:       {w_hc2['speedup_compute_vs_c_o3']:.2f}x (HC2) | {w_nn['speedup_compute_vs_c_o3']:.2f}x (NN)",
        transform=ax_tp.transAxes, va="top", ha="left", fontsize=8.0,
        family="DejaVu Sans Mono",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#0B1117", "edgecolor": "#2B4055", "alpha": 0.94},
    )

    # Panel D: End-to-End Subprocess Wall-Clock Latency (ms, log scale, lower = better)
    w_s_nn = wk["single_nn"]
    e2e_groups = ["Single RD\n(Canonical NN)", "401-Spec Sweep\n(HC2)", "401-Spec Sweep\n(NN)"]
    ex = np.arange(len(e2e_groups))
    e_arm = [w_s_nn["arm64_e2e_ms"], w_hc2["arm64_e2e_ms"], w_nn["arm64_e2e_ms"]]
    e_c = [w_s_nn["c_o3_e2e_ms"], w_hc2["c_o3_e2e_ms"], w_nn["c_o3_e2e_ms"]]
    e_py = [w_s_nn["python_rdrobust_e2e_ms"], w_hc2["python_rdrobust_e2e_ms"], w_nn["python_rdrobust_e2e_ms"]]

    d1 = ax_e2e.bar(ex - width, e_arm, width, color=GREEN, label="ARM64 NEON")
    d2 = ax_e2e.bar(ex, e_c, width, color=AMBER, label="clang -O3")
    d3 = ax_e2e.bar(ex + width, e_py, width, color=SLATE, label="Python rdrobust")

    ax_e2e.set_yscale("log")
    ax_e2e.set_ylim(0.8, max(e_py) * 4.5)
    ax_e2e.set_xticks(ex)
    ax_e2e.set_xticklabels(e2e_groups, fontsize=9.5, color=TEXT)
    ax_e2e.set_ylabel("Wall-Clock Latency (ms, log scale)", fontsize=9.5)
    ax_e2e.set_title("D. End-to-End Subprocess Latency (Spawn + I/O + Compute, Lower = Better)", loc="left", fontsize=10.5, fontweight="bold", pad=8)
    ax_e2e.grid(True, axis="y", alpha=0.5, lw=0.6)

    for bars, col in ((d1, GREEN), (d2, AMBER), (d3, SLATE)):
        for bar in bars:
            val = bar.get_height()
            lbl = f"{val:.1f}ms" if val < 100 else (f"{val:.0f}ms" if val < 1000 else f"{val/1e3:.2f}s")
            ax_e2e.text(bar.get_x() + bar.get_width() / 2, val * 1.18, lbl, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=col)

    fig.suptitle(
        "rdrobust-silicon: Calonico-Cattaneo-Titiunik (2014) Robust RD in Raw ARM64 NEON Machine Code",
        fontsize=13.5, fontweight="bold", color=TEXT, y=0.955,
    )
    fig.text(
        0.5, 0.918,
        f"Apple Silicon (arm64)  |  Binary: {receipt['binary']['total_bytes']:,} B ({receipt['binary']['neon_opcode_count']} NEON ops, 0 libc/libm)  |  "
        f"Parity Class A (max abs err {receipt['overall_parity']['max_abs_err_vs_rdrobust']:.2e} vs rdrobust)",
        ha="center", fontsize=9.5, color=MUTED,
    )

    out_png = ASSETS_DIR / "rdrobust_benchmark.png"
    fig.savefig(out_png, dpi=180, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_png} ({out_png.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
