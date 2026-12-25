<p align="center">
  <img src="assets/header.jpg" alt="rdrobust-silicon header" width="100%">
</p>

# rdrobust-silicon

**Calonico-Cattaneo-Titiunik (2014) Robust Bias-Corrected Regression Discontinuity and High-Throughput Bandwidth/Cutoff Sweeps in Raw ARM64 NEON Machine Code.**

`rdrobust-silicon` emits a self-assembled, ad-hoc SHA-256 signed Apple Silicon Mach-O executable (`dist/rdrobust_arm64`, **16,635 bytes**, **1,496 ARM64 instructions**, **184 NEON 128-bit SIMD opcodes**, **zero imported symbols (`nm -u` empty)**, direct XNU `svc #0x80` syscalls) directly from Python without invoking `clang`, `as`, `ld`, or `codesign`. *(As required by the macOS arm64 loader, the Mach-O header carries `LC_LOAD_DYLINKER` for `/usr/lib/dyld` and `LC_LOAD_DYLIB` for `/usr/lib/libSystem.B.dylib`, with zero calls into `libSystem` or `libm`.)*

Across **1,419 query evaluations (815 distinct Sharp RD specifications)** on the canonical Cattaneo-Frandsen-Titiunik (2015) U.S. Senate incumbency dataset (`1,390` raw records, 1914–2010; **`N = 1,297` complete estimation observations, 1914–2004**), `dist/rdrobust_arm64` achieves **Class A tolerance-verified FP64 parity** (`<= 1e-11` absolute and `<= 1e-10` relative) against official Python [`rdrobust`](https://github.com/rdpackages/rdrobust) 2.1.4 (measured worst-case absolute error **`6.54e-13`**, worst-case relative error **`1.01e-11`**, exact integer `N_h`). Given pre-computed bandwidths `(h, b)`, it runs **214.1x–456.0x faster** than Python `rdrobust` (compute-only), **226.7x–350.4x faster** end-to-end, **1.01x–1.03x** vs an equally-vectorized 2-lane SIMD C baseline on HC2 (`0.87x–0.95x` on NN where vectorized C is slightly faster), and **1.46x–1.47x faster** on HC2 than strict scalar-reduction `clang -O3 -mcpu=native`.

<p align="center">
  <img src="assets/rdrobust_benchmark.png" alt="U.S. Senate RD estimates, 200-bandwidth sensitivity sweep, and ARM64 NEON throughput benchmarks" width="100%">
</p>

---

## Primary-Source Dataset & Canonical Replication

- **Dataset:** `data/rdrobust_RDsenate.csv` (`1,390` total rows spanning 1914–2010; `1,297` complete `(margin, vote)` estimation observations spanning **1914–2004** — 595 left of `c = 0`, 702 right of `c = 0`, with 93 rows in 2006–2010 missing `t+2` `vote`; SHA-256 `2ce48a5b13499a6ed9c949f5ea64657ff6c131ded582fc7f7f58c92e924f90cd`).
- **Primary Source:** Official [`rdpackages/rdrobust`](https://raw.githubusercontent.com/rdpackages/rdrobust/main/Python/rdrobust/src/rdrobust/data/rdrobust_RDsenate.csv) repository; provenance and binary SHA-256 checksums are recorded and verified on disk in [`data/manifest.json`](data/manifest.json).
- **Pre-Computed Bandwidths:** Canonical MSE-optimal bandwidths (`h* = 17.754398`, `b* = 28.028089`, referenced in the header graphic and tables below) are pre-computed by `rdrobust`/`rdbwselect(bwselect="mserd", kernel="tri", vce="nn")` and passed into `dist/rdrobust_arm64` via the `RDRBIN01` query table; bandwidth selection itself is not implemented inside the binary.
- **Citations:**
  - Cattaneo, M. D., Frandsen, B., and R. Titiunik (2015). *Randomization Inference in the Regression Discontinuity Design: An Application to the Study of Party Advantages in the U.S. Senate.* Journal of Causal Inference 3(1): 1–24.
  - Calonico, S., Cattaneo, M. D., and R. Titiunik (2014). *Robust Nonparametric Confidence Intervals for Regression-Discontinuity Designs.* Econometrica 82(6): 2295–2326.

### Canonical U.S. Senate RD Parity (`c = 0`, Triangular Kernel, `p = 1, q = 2`, Pre-Computed MSE-Optimal `h = 17.754398`, `b = 28.028089`)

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

### Genuine Non-Crossing Placebo Falsification Checks (Cattaneo-Idrobo-Titiunik Subsamples)

To evaluate clean placebo cutoffs without contaminating windows across the true treatment threshold `c = 0`, we restrict estimation strictly to the control (`margin < 0`, `N = 595`) and treated (`margin >= 0`, `N = 702`) subsamples separately at their respective medians using `rdbwselect` MSE-optimal bandwidths (`tri`, `NN`):

| Clean Subsample | Cutoff `c` | `(h, b)` (Pre-Computed) | `tau_bc` (pp) | `SE_rb` | `z_rb` | `(N_h-, N_h+)` | Max Abs Err vs `rdrobust` |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| Control only (`margin < 0`, `N=595`) | `-13.295` | `(5.232, 6.996)` | `-2.601` | `4.231` | `-0.615` | `(77, 94)` | `8.53e-14` |
| Treated only (`margin >= 0`, `N=702`) | `+20.530` | `(5.627, 8.770)` | `+0.464` | `5.483` | `+0.085` | `(65, 67)` | `3.20e-13` |

Both clean non-crossing placebos are statistically indistinguishable from zero. *(Note: the separate 200-cutoff grid workload `c in [-25, +25]` at fixed canonical `(h*, b*)` used in the benchmark suite below has `141/200` main windows and `200/200` bias windows crossing `c = 0`; it is a **computational cutoff-grid sensitivity benchmark**, not a clean falsification test.)*

---

## Performance Benchmarks (Apple M5, Apple clang 21.0.0)

All three native executables use the exact same `mmap` binary protocol (`RDRBIN01`/`RDRBOUT1`), identical algorithm (`O(log N)` binary-search windowing, 14-moment Pass 1, closed-form `2x2` + `3x3` Cholesky inversion with singularity/conditioning guards, scalar-reduced influence-weight Pass 2), identical bounds validation, and identical hardware monotonic timer (`cntvct_el0` / `cntfrq_el0`). Pass 1 and HC Pass 2 hoist kernel dispatch outside inner loops; NN Pass 2 evaluates kernel weights per observation in both ARM64 and C.

To ensure fair comparison:
- **Two C baselines** are compiled with identical `clang -O3 -mcpu=native -Wall -Wextra -lm` flags (no `-ffast-math`):
  1. **Vectorized C (`baselines/c/rdrobust_c_simd.c`)**: adds `#pragma clang loop vectorize(enable) vectorize_width(2)` on Pass 1 and HC Pass 2 loops, giving Clang the same 2-lane FP64 SIMD reduction freedom our hand-assembled NEON uses.
  2. **Scalar-reduction C (`baselines/c/rdrobust_c.c`)**: default Clang auto-vectorization (which vectorizes HC Pass 2 and NN sums, but leaves Pass 1 scalar due to Clang's strict FP reduction cost model).
- **Interleaved trials (`n = 9`)** rotate execution order across `rdrobust_arm64`, `rdrobust_c_simd`, and `rdrobust_c` on every trial.
- **Python `rdrobust` (`2.1.4`)** compute timings use `time.perf_counter_ns()` over `n = 5..7` in-process trials with pandas `.iloc` extraction excluded from the timed compute loop; Python end-to-end subprocess timings (`n = 5`) read `RDRBIN01`, run `rdrobust`, and write matching `RDRBOUT1` output files. Full medians, min/max, and IQRs are recorded in [`data/benchmark_results.json`](data/benchmark_results.json).

### Compute-Only Timings (Medians) & Parity

| Workload | Specs | `rdrobust_arm64` (NEON) | `clang -O3` (2-lane SIMD) | `clang -O3` (Scalar Red.) | Python `rdrobust` (`perf_counter_ns`) | ARM64 vs C-SIMD | ARM64 vs C-Scalar | ARM64 vs Python | Max Abs Err vs `rdrobust` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single Canonical RD (`NN`) | 1 | `0.0080 ms` | `0.0070 ms` | `0.0074 ms` | `3.22 ms` | `0.87x` | `0.93x` | **403.5x** | `2.77e-13` |
| Single Canonical RD (`HC2`) | 1 | `0.0023 ms` | `0.0024 ms` | `0.0034 ms` | `0.57 ms` | **1.03x** | **1.47x** | **248.9x** | `2.77e-13` |
| All 15 `(kernel x vce)` Grid | 15 | `0.0521 ms` | `0.0456 ms` | `0.0579 ms` | `15.65 ms` | `0.87x` | **1.11x** | **300.4x** | `6.25e-13` |
| 200-Bandwidth Sweep (`HC2`) | 200 | `0.5024 ms` | `0.5099 ms` | `0.7370 ms` | `107.58 ms` | **1.01x** | **1.47x** | **214.1x** | `6.25e-13` |
| 200-Bandwidth Sweep (`NN`) | 200 | `1.7921 ms` | `1.6967 ms` | `1.7932 ms` | `729.54 ms` | `0.95x` | `1.00x` | **407.1x** | `6.25e-13` |
| 200-Cutoff Grid Benchmark (`HC2`) | 200 | `0.4124 ms` | `0.4210 ms` | `0.6060 ms` | `105.36 ms` | **1.02x** | **1.47x** | **255.5x** | `6.54e-13` |
| **401-Spec Combined Sweep (`HC2`)** | **401** | **`0.9365 ms`** (`428k/s`) | `0.9478 ms` (`423k/s`) | `1.3655 ms` (`294k/s`) | `219.19 ms` (`1.8k/s`) | **1.01x** | **1.46x** | **234.0x** | **`6.54e-13`** |
| **401-Spec Combined Sweep (`NN`)** | **401** | **`3.0849 ms`** (`130k/s`) | **`2.8659 ms`** (`140k/s`) | `3.1441 ms` (`128k/s`) | `1,406.66 ms` (`285/s`) | `0.93x` | **1.02x** | **456.0x** | **`6.54e-13`** |

### End-to-End Subprocess Wall-Clock Timings (Spawn + Read + Compute + Write)

| Workload | `rdrobust_arm64` | `clang -O3` (SIMD) | `clang -O3` (Scalar) | Python `rdrobust` | End-to-End Speedup vs Python |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Single Canonical RD (`NN`) | `2.47 ms` | `2.50 ms` | `2.45 ms` | `659.4 ms` | **266.5x** |
| Single Canonical RD (`HC2`) | `2.79 ms` | `2.76 ms` | `2.81 ms` | `632.7 ms` | **226.7x** |
| 401-Spec Combined Sweep (`HC2`) | `3.49 ms` | `3.57 ms` | `3.94 ms` | `871.4 ms` | **249.8x** |
| 401-Spec Combined Sweep (`NN`) | `6.24 ms` | `5.93 ms` | `6.16 ms` | `2,186.9 ms` | **350.4x** |

**What the C comparison actually shows:** On HC2 workloads, hand-assembled ARM64 NEON beats default `clang -O3` (`1.46x–1.47x`) because Clang's cost model skips Pass 1 vectorization under strict scalar FP reduction ordering (even though Clang already vectorizes all nine HC Pass 2 loops). Once Clang is permitted 2-lane FP64 reduction vectorization via `#pragma clang loop vectorize(enable) vectorize_width(2)` (no `-ffast-math`), vectorized C essentially ties hand-assembled ARM64 NEON on HC2 (`1.01x–1.03x`, max diff `2.63e-13`) and beats it by `~5%–13%` on NN (`0.87x–0.95x`) because Clang auto-vectorizes the short inner NN neighbor-sum loop and schedules scalar tie-scanning aggressively. The achievement of `dist/rdrobust_arm64` is matching `clang -O3` vectorized C within a few percent (and beating Python `rdrobust` by **214x–456x**) in a **16.2 KiB** binary emitted directly from Python with zero C compiler, zero linker, and zero `libc`/`libm` calls.

---

## Verified ARM64 NEON Disassembly (`otool -tvj dist/rdrobust_arm64`)

Binary hygiene verified: `16,635 B` total (`5,984 B` code, `332 B` rodata, `1,496` instructions, `184` NEON opcodes), `nm -u` empty, `codesign -vvv` valid on disk, zero `mov x*, sp` anywhere.

| Address | Machine Word | Instruction | Role in `rdrobust_arm64` |
| :--- | :--- | :--- | :--- |
| `0x1000011a0` | `d53be000` | `mrs x0, CNTFRQ_EL0` | Read Apple Silicon hardware timer frequency |
| `0x1000011a8` | `d5033fdf` | `isb` | Instruction barrier before compute-only timing window |
| `0x1000011ac` | `d53be040` | `mrs x0, CNTVCT_EL0` | Monotonic compute-start cycle counter (0 syscall overhead) |
| `0x1000019b4` | `4ee0f843` | `fabs.2d v3, v2` | 2-wide FP64 `|X_i - c|` in Pass 1 moment loop |
| `0x1000019c8` | `4e6ef484` | `fmax.2d v4, v4, v14` | Branchless 2-wide triangular kernel `max(1 - |u|, 0)` |
| `0x1000019f8` | `4e62cd13` | `fmla.2d v19, v8, v2` | 2-wide FP64 FMA accumulating `S_{h,3} += w_h * d^3` |
| `0x100001a14` | `4e66cd5a` | `fmla.2d v26, v10, v6` | 2-wide FP64 FMA accumulating `S_{b,4} += w_b * d^4` |
| `0x100001b44` | `7e70da10` | `faddp.2d d16, v16` | Horizontal reduction of 2-lane NEON moment accumulator |
| `0x100001f18` | `4ee7ce48` | `fmls.2d v8, v18, v7` | 2-wide CCT bias-corrected influence weight `g_b = g_h - gamma * m_i` |
| `0x1000025cc` | `1e602000` | `fcmp d0, d0` | Explicit NaN guard before decimal formatting (`nan` / `inf` / `-inf`) |
| `0x100001184` | `d4001001` | `svc #0x80` | Direct XNU kernel trap (`SYS_mmap` / `SYS_write` / `SYS_exit`, 0 libc calls) |

---

## Architecture, Input Safety & Exact Algebraic Reduction

Instead of materializing `n x 2` and `n x 3` design matrices and performing repeated matrix-matrix products as in `rdrobust`, `rdrobust_arm64` validates every input header/offset/enum code up front and reduces each side of the cutoff `c` to two streaming passes over the binary-searched active slice `[lo, hi)`:

1. **Header & Query Validation:** Validates file size, magic (`RDRBIN01`), overflow-safe array/query extents (`n_obs`, `n_queries`, `x_offset`, `y_offset`, `q_offset`), anonymous `mmap` success, `n_queries == 0` safety, and query enum bounds (`kernel in {0,1,2}`, `vce in {0..4}`, `nnmatch >= 1` for NN). Invalid headers/codes exit cleanly with non-zero status (`6`, `8`, `9`).
2. **Pass 1 (128-bit NEON 14-moment accumulation):** Guards finite positive bandwidths (`h > 0`, `b > 0`), sufficient support (`n_h >= 2`, `n_b >= 3`; HC1 `n_h > 2`, `neff > 3`), and accumulates `S_{h,0..3}`, `T_{h,0..1}`, `S_{b,0..4}`, `T_{b,0..2}` in `v16`–`v29` with zero heap allocations.
3. **Closed-form inversion with singularity guards:** Solves the `2 x 2` local-linear system `G_p` analytically (checking `sh0 > 1e-18`, `detp > 1e-18`, and `detp > 1e-14 * sh0 * sh2`) and inverts the `3 x 3` local-quadratic Hankel matrix `G_q` via FP64 Cholesky (`L * L^T`, checking positive absolute & relative pivots on `L00`, `L11`, `L22`). Singular or degenerate regressions write explicit IEEE-754 `NaN` to binary output and print literal `nan` on stdout.
4. **Pass 2 (Scalar-reduced variance sandwich):** Because `(G_p^{-1} Q_q^T diag(r^2) Q_q G_p^{-1})_{0,0}` collapses to `sum_i r_i^2 g_{b,i}^2`, both HC0/HC1/HC2/HC3 (with 2-wide NEON Horner leverage polynomials `h_{ii,p}, h_{ii,q}`) and CCT nearest-neighbor (`vce=nn`, tie-aware `nnmatch`) evaluate with `O(1)` memory.

---

## Reproduction & 6-Gate Verification

```bash
# 1. Prepare binary datasets & SHA-256 manifest from primary CSV
uv run --with numpy --with pandas python3 scripts/prepare_data.py

# 2. Build binaries & run full interleaved benchmark + regenerate chart
python3 silicon/build_rdrobust.py
clang -O3 -mcpu=native -Wall -Wextra -o build/rdrobust_c baselines/c/rdrobust_c.c -lm
clang -O3 -mcpu=native -Wall -Wextra -o build/rdrobust_c_simd baselines/c/rdrobust_c_simd.c -lm
uv run --with rdrobust --with numpy --with pandas python3 scripts/benchmark.py
uv run --with matplotlib --with numpy --with pandas python3 scripts/make_chart.py

# 3. Run all 6 verification gates (build ARM64 + both C baselines, hygiene, full parity/singularity/bounds tests, SHA-256 receipt integrity, CI cost guard)
./scripts/verify.sh

# 4. Run the standalone 16.2 KiB ARM64 NEON binary directly
./dist/rdrobust_arm64 data/senate_single_nn.bin /tmp/out.bin
```

---

## Scope, Limitations & Where We Lose

- **Equally-vectorized C parity:** When Clang is allowed 2-lane FP64 SIMD reductions (`rdrobust_c_simd.c`), C matches `dist/rdrobust_arm64` on HC2 (`~1.01x`) and outperforms it by `5%–13%` on NN (`0.87x–0.95x`). Hand-assembled ARM64 NEON is not faster than equally-vectorized C on NN; its value is zero-dependency reproducibility in a 16.2 KiB standalone executable.
- **Bandwidth selection (`rdbwselect`):** `rdrobust_arm64` evaluates CCT point estimates, bias corrections, and robust standard errors **given `(h_l, h_r, b_l, b_r)`**. Full data-driven MSE/CER bandwidth selection (`mserd`, `msetwo`, `cerrd`, covariate-adjusted regularization, mass-point pilot rules) remains the job of `rdrobust`/`rdbwselect`.
- **Single-`Y` query format (no built-in `Y` permutation):** Each `RDRBIN01` file stores one `(X, Y)` dataset and a table of `(c, h_l, h_r, b_l, b_r, kernel, vce, nnmatch)` queries. This directly accelerates bandwidth sensitivity grids, kernel/VCE grids, and cutoff sweeps, but does not directly permute `Y` for randomization inference without packing separate inputs.
- **NN tie complexity:** Without ties, the two-pointer nearest-neighbor variance estimator runs in `O(n)` time per side; under heavy mass-point ties in `X`, repeated scanning and summation over tied groups has **`O(n^2)` worst-case** time complexity.
- **Singularity & numerical conditioning:** Regressions with non-positive/non-finite bandwidths, insufficient local support (`n_h < 2`, `n_b < 3`, or HC1 `n_h <= 2` / `neff <= 3`), or singular/ill-conditioned normal matrices (`det <= 1e-18` or relative pivot `<= 1e-14`) return `NaN` rather than attempting ridge regularization or Moore-Penrose pseudoinverses.
- **Fuzzy RD, covariates, kink derivatives (`deriv >= 1`), and cluster-robust CRV2/CRV3:** Not implemented in this Sharp RD kernel (`p = 1, q = 2, deriv = 0`).
- **Single-run CLI overhead & platform specificity:** Launching a macOS CLI process costs `~2.5 ms` (dwarfing the `2.3–8.0 us` single-spec compute kernel), so batch sweeps gain the most. `dist/rdrobust_arm64` targets macOS Apple Silicon (`arm64` Mach-O with XNU `svc #0x80`).

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (rdrobust-silicon):** **No for general production (`1.01×`, statistical tie vs matched NEON-C / LLVM) — Rust / C with explicit NEON intrinsics is the pragmatic choice.** Ties matched NEON-C (1.01× HC2, 0.93× NN) while crushing Python rdrobust 234×–456×; Rust/C captures the entire speedup over Python/R with zero assembly maintenance. Virtually all of the speedup over scalar C (`1.46×`) and high-level runtimes comes from algorithmic design and 128-bit NEON vectorization — both equally achievable in Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) with cross-platform portability and compile-time safety. Raw ARM64+NEON's distinct value here is the `16,635 B` zero-libc Mach-O footprint and direct instruction-level auditability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-Reduction C (`-O3 -mcpu=native`) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`401-Spec Combined RD Sweep (HC2: 1.01×; NN: 0.93×)`) | **`0.9365 ms`** (`1.00×`) | `0.9478 ms` (**`1.01×`**) | `1.3655 ms` (`1.46×`) | 219.19 ms (`234.0×` vs Python rdrobust (456× on NN)) |
| **Binary Footprint & Imports** | **`16,635 B`**, `249` NEON/Q ops, **`0` libc/libm imports** | `33,888 B` (`clang`/LLVM; same backend as `rustc`) | `33,880 B` (`clang`/LLVM, `libSystem`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

---

## License

MIT License — see [`LICENSE`](LICENSE).
