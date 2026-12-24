<p align="center">
  <img src="assets/header.jpg" alt="rdrobust-silicon header" width="100%">
</p>

# rdrobust-silicon

**Calonico-Cattaneo-Titiunik (2014) Robust Bias-Corrected Regression Discontinuity and High-Throughput Bandwidth/Placebo Sweeps in Raw ARM64 NEON Machine Code.**

`rdrobust-silicon` emits a standalone, ad-hoc SHA-256 signed Apple Silicon Mach-O executable (`dist/rdrobust_arm64`, **16,635 bytes**, **1,280 ARM64 instructions**, **184 NEON 128-bit SIMD opcodes**, **zero `libc`/`libm` imports**, direct XNU `svc #0x80` syscalls) directly from Python without invoking `clang`, `as`, `ld`, or `codesign`.

Across **1,219 Sharp RD specifications** on the canonical Cattaneo-Frandsen-Titiunik (2015) U.S. Senate incumbency dataset (`N = 1,297` complete elections, 1914–2010), `dist/rdrobust_arm64` achieves **Class A exact IEEE-754 FP64 parity** against official Python [`rdrobust`](https://github.com/rdpackages/rdrobust) (worst-case absolute error **`6.54e-13`**, worst-case relative error **`1.01e-11`**) while running **239x–548x faster** than Python `rdrobust` (compute-only), **251x–367x faster** end-to-end, and **1.12x–1.46x faster** than a matched-algorithm, kernel-hoisted `clang -O3 -mcpu=native` C baseline.

<p align="center">
  <img src="assets/rdrobust_benchmark.png" alt="U.S. Senate RD estimates, 200-bandwidth sensitivity sweep, and ARM64 NEON throughput benchmarks" width="100%">
</p>

---

## Primary-Source Dataset & Canonical Replication

- **Dataset:** `data/rdrobust_RDsenate.csv` (1,390 total rows; 1,297 complete `(margin, vote)` pairs: 595 left of `c = 0`, 702 right of `c = 0`; years 1914–2010; SHA-256 `2ce48a5b13499a6ed9c949f5ea64657ff6c131ded582fc7f7f58c92e924f90cd`).
- **Primary Source:** Official [`rdpackages/rdrobust`](https://raw.githubusercontent.com/rdpackages/rdrobust/main/Python/rdrobust/src/rdrobust/data/rdrobust_RDsenate.csv) repository; provenance and binary checksums recorded in [`data/manifest.json`](data/manifest.json).
- **Citations:**
  - Cattaneo, M. D., Frandsen, B., and R. Titiunik (2015). *Randomization Inference in the Regression Discontinuity Design: An Application to the Study of Party Advantages in the U.S. Senate.* Journal of Causal Inference 3(1): 1–24.
  - Calonico, S., Cattaneo, M. D., and R. Titiunik (2014). *Robust Nonparametric Confidence Intervals for Regression-Discontinuity Designs.* Econometrica 82(6): 2295–2326.

### Canonical U.S. Senate RD Parity (`c = 0`, Triangular Kernel, `p = 1, q = 2`, CCT MSE-Optimal `h = 17.754398`, `b = 28.028089`)

| Quantity | Official Python `rdrobust` | `rdrobust_arm64` (Raw ARM64 NEON) | Abs. Error | Parity Class |
| :--- | ---: | ---: | ---: | :---: |
| Conventional Estimate (`tau_conv`) | `7.414130749110434` | `7.414130749110711` | `2.77e-13` | Class A |
| Bias-Corrected Estimate (`tau_bc`) | `7.506502364866762` | `7.506502364866876` | `1.14e-13` | Class A |
| Conventional SE (`NN`, `nnmatch=3`) | `1.458715988906186` | `1.458715988906185` | `1.78e-15` | Class A |
| CCT Robust SE (`NN`, `nnmatch=3`) | `1.741258375323445` | `1.741258375323441` | `4.00e-15` | Class A |
| CCT Robust z-stat (`NN`, `nnmatch=3`) | `4.310964111499192` | `4.310964111499267` | `7.55e-14` | Class A |
| Conventional SE (`HC2` leverage) | `1.461695239845073` | `1.461695239845072` | `1.11e-15` | Class A |
| CCT Robust SE (`HC2` leverage) | `1.748976661459880` | `1.748976661459873` | `7.11e-15` | Class A |
| Effective Obs. `(N_h-, N_h+)` | `(360, 323)` | `(360, 323)` | `0` (exact) | Exact |

All **15 `(kernel x vce)` combinations** (`triangular`, `epanechnikov`, `uniform` x `nn`, `hc0`, `hc1`, `hc2`, `hc3`) match live Python `rdrobust` within **`6.25e-13`** max absolute error (`9.08e-14` max relative error).

---

## Performance Benchmarks (Apple Silicon arm64)

Every native benchmark uses the exact same `mmap` binary format (`RDRBIN01`/`RDRBOUT1`), identical algorithm (O(log N) binary-search windowing, 14-moment Pass 1, closed-form 2x2 + 3x3 Cholesky inversion, scalar-reduced influence-weight Pass 2), and identical hardware monotonic timer (`cntvct_el0` / `cntfrq_el0`). The C baseline (`baselines/c/rdrobust_c.c`) hoists kernel and VCE dispatch outside inner loops and is compiled with `clang -O3 -mcpu=native`. Full machine-readable receipt: [`data/benchmark_results.json`](data/benchmark_results.json).

### Compute-Only Timings & Parity

| Workload | Specs | `rdrobust_arm64` (NEON) | `clang -O3 -mcpu=native` | Python `rdrobust` | Speedup vs C | Speedup vs Python | Max Abs Err vs `rdrobust` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single Canonical RD (`NN`) | 1 | `0.0068 ms` | `0.0077 ms` | `3.74 ms` | **1.12x** | **547.6x** | `2.77e-13` |
| Single Canonical RD (`HC2`) | 1 | `0.0024 ms` | `0.0035 ms` | `0.72 ms` | **1.44x** | **296.7x** | `2.77e-13` |
| All 15 `(kernel x vce)` Grid | 15 | `0.0516 ms` | `0.0633 ms` | `16.96 ms` | **1.23x** | **328.9x** | `6.25e-13` |
| 200-Bandwidth Sweep (`HC2`) | 200 | `0.5229 ms` | `0.7638 ms` | `118.98 ms` | **1.46x** | **227.5x** | `6.25e-13` |
| 200-Bandwidth Sweep (`NN`) | 200 | `1.6290 ms` | `1.8202 ms` | `690.83 ms` | **1.12x** | **424.1x** | `6.25e-13` |
| 200-Placebo Cutoff Sweep (`HC2`) | 200 | `0.3892 ms` | `0.5580 ms` | `102.83 ms` | **1.43x** | **264.2x** | `6.54e-13` |
| **401-Spec Combined Sweep (`HC2`)** | **401** | **`0.8589 ms`** (`467k/s`) | `1.2427 ms` (`323k/s`) | `205.52 ms` (`2.0k/s`) | **1.45x** | **239.3x** | **`6.54e-13`** |
| **401-Spec Combined Sweep (`NN`)** | **401** | **`2.6188 ms`** (`153k/s`) | `3.0461 ms` (`132k/s`) | `1,271.29 ms` (`315/s`) | **1.16x** | **485.4x** | **`6.54e-13`** |

### End-to-End Subprocess Wall-Clock Timings (Spawn + File I/O + Compute + Write)

| Workload | `rdrobust_arm64` | `clang -O3` | Python `rdrobust` | End-to-End Speedup vs Python |
| :--- | ---: | ---: | ---: | ---: |
| Single Canonical RD (`NN`) | `2.56 ms` | `2.73 ms` | `733.5 ms` | **286.4x** |
| Single Canonical RD (`HC2`) | `2.67 ms` | `2.89 ms` | `701.7 ms` | **262.5x** |
| 401-Spec Combined Sweep (`HC2`) | `3.45 ms` | `3.84 ms` | `866.8 ms` | **251.1x** |
| 401-Spec Combined Sweep (`NN`) | `5.59 ms` | `6.09 ms` | `2,051.4 ms` | **366.8x** |

**Why raw ARM64 NEON beats `clang -O3 -mcpu=native` by 1.45x on HC2:** Strict IEEE-754 FP64 semantics prevent `clang -O3` (without `-ffast-math`) from reassociating the 14 moment reductions and 2 variance reductions into 2-wide SIMD lanes. Our hand-assembled NEON kernel maintains 14 independent `2 x FP64` vector accumulators (`v16`–`v29`) entirely in registers with zero spills, computes branchless kernel weights (`fabs.2d`, `fmax.2d`, `fcmge.2d`), evaluates Horner leverage polynomials in 2-wide NEON, and reduces via `faddp.2d` once per side while retaining `~1e-13` parity.

---

## Verified ARM64 NEON Disassembly (`otool -tvj dist/rdrobust_arm64`)

Binary hygiene verified: `16,635 B` total (`5,120 B` code, `280 B` rodata, `1,280` instructions), `nm -u` empty, `codesign -vvv` valid on disk, zero `mov x*, sp` anywhere.

| Address | Machine Word | Instruction | Role in `rdrobust_arm64` |
| :--- | :--- | :--- | :--- |
| `0x1000010c8` | `d53be000` | `mrs x0, CNTFRQ_EL0` | Read Apple Silicon hardware timer frequency |
| `0x1000010d0` | `d5033fdf` | `isb` | Instruction barrier before compute-only timing window |
| `0x1000010d4` | `d53be040` | `mrs x0, CNTVCT_EL0` | Monotonic compute-start cycle counter (0 syscall overhead) |
| `0x100001744` | `4ee0f843` | `fabs.2d v3, v2` | 2-wide FP64 `|X_i - c|` in Pass 1 moment loop |
| `0x100001758` | `4e6ef484` | `fmax.2d v4, v4, v14` | Branchless 2-wide triangular kernel `max(1 - |u|, 0)` |
| `0x100001788` | `4e62cd13` | `fmla.2d v19, v8, v2` | 2-wide FP64 FMA accumulating `S_{h,3} += w_h * d^3` |
| `0x1000017a4` | `4e66cd5a` | `fmla.2d v26, v10, v6` | 2-wide FP64 FMA accumulating `S_{b,4} += w_b * d^4` |
| `0x1000018d4` | `7e70da10` | `faddp.2d d16, v16` | Horizontal reduction of 2-lane NEON moment accumulator |
| `0x100001c44` | `4ee7ce48` | `fmls.2d v8, v18, v7` | 2-wide CCT bias-corrected influence weight `g_b = g_h - gamma * m_i` |
| `0x1000010bc` | `d4001001` | `svc #0x80` | Direct XNU kernel trap (`SYS_mmap` / `SYS_write` / `SYS_exit`, 0 libc) |

---

## Architecture & Exact Algebraic Reduction

Instead of materializing `n x 2` and `n x 3` design matrices and performing repeated matrix-matrix products as in `rdrobust`, `rdrobust_arm64` reduces each side of the cutoff `c` to two streaming passes over the binary-searched active slice `[lo, hi)`:

1. **Pass 1 (128-bit NEON 14-moment accumulation):** Accumulates `S_{h,0..3}`, `T_{h,0..1}`, `S_{b,0..4}`, `T_{b,0..2}` in `v16`–`v29` with zero heap allocations.
2. **Closed-form inversion:** Solves the `2 x 2` local-linear system `G_p` analytically and inverts the `3 x 3` local-quadratic Hankel matrix `G_q` via exact FP64 Cholesky (`L * L^T`, matching `rdrobust`'s `scipy.linalg.cho_factor`), yielding `beta_p`, `beta_q`, bias factor `gamma = (G_p^{-1})_{0,0} S_{h,2} + (G_p^{-1})_{0,1} S_{h,3}`, and `mu_bc = beta_{p,0} - beta_{q,2} * gamma`.
3. **Pass 2 (Scalar-reduced variance sandwich):** Because `(G_p^{-1} Q_q^T diag(r^2) Q_q G_p^{-1})_{0,0}` collapses to `sum_i r_i^2 g_{b,i}^2` with scalar influence weights `g_{h,i} = w_{h,i}(a_0 + a_1 d_i)` and `g_{b,i} = g_{h,i} - gamma * w_{b,i}(c_0 + c_1 d_i + c_2 d_i^2)`, both HC0/HC1/HC2/HC3 (with 2-wide NEON Horner leverage polynomials `h_{ii,p}, h_{ii,q}`) and CCT nearest-neighbor (`vce=nn`, tie-aware `nnmatch=3`) evaluate in O(n) time and O(1) memory.

---

## Reproduction & 6-Gate Verification

```bash
# 1. Prepare binary datasets & SHA-256 manifest from primary CSV
uv run --with numpy --with pandas python3 scripts/prepare_data.py

# 2. Run all 6 verification gates (build ARM64, build C baseline, hygiene, parity, receipt, CI cost guard)
./scripts/verify.sh

# 3. Re-run full benchmark & regenerate assets/rdrobust_benchmark.png
uv run --with rdrobust --with numpy --with pandas python3 scripts/benchmark.py
uv run --with matplotlib --with numpy --with pandas python3 scripts/make_chart.py

# 4. Run the standalone 16.2 KiB ARM64 NEON binary directly
./dist/rdrobust_arm64 data/senate_single_nn.bin /tmp/out.bin
```

---

## Scope, Limitations & Where We Lose

- **Bandwidth selection (`rdbwselect`):** `rdrobust_arm64` evaluates exact CCT point estimates, bias corrections, and robust standard errors **given `(h_l, h_r, b_l, b_r)`**. Full data-driven MSE/CER bandwidth selection (`mserd`, `msetwo`, `cerrd`, covariate-adjusted regularization, mass-point pilot rules) remains the job of `rdrobust`/`rdbwselect`; the intended workflow is computing `h*, b*` once and fanning out hundreds or thousands of sensitivity, placebo, or permutation specifications natively.
- **Fuzzy RD, covariates, kink derivatives (`deriv >= 1`), and cluster-robust CRV2/CRV3:** Not implemented in the 16.2 KiB Sharp RD kernel (`p = 1, q = 2, deriv = 0`). Use full `rdrobust` whenever covariates, fuzzy compliance, higher-order polynomials, or clustered inference are required.
- **Single-run CLI overhead:** Launching a standalone CLI process on macOS costs `~2.5 ms` of process spawn + Mach-O load + `mmap`/`write` I/O, which dwarfs the `2.4–6.8 us` compute kernel on a single specification. The advantage is largest for batch sensitivity grids, placebo cutoff sweeps, and randomization-inference loops (`100`–`100,000` queries in a single binary invocation).
- **Platform specificity:** `dist/rdrobust_arm64` targets macOS Apple Silicon (`arm64` Mach-O with XNU `svc #0x80`). It does not execute on x86_64 or Linux without porting the ELF emitter and syscall numbers.

---

## License

MIT License — see [`LICENSE`](LICENSE).
