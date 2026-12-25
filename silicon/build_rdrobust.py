"""Raw ARM64 + 128-bit NEON Mach-O executable generator for `rdrobust-silicon`.

Emits a standalone, ad-hoc SHA-256 signed Apple Silicon Mach-O executable
(`dist/rdrobust_arm64`, <= 64 KiB, zero clang/ld/libc/libm, direct XNU `svc #0x80`)
implementing Calonico-Cattaneo-Titiunik (2014) local linear (p=1) + local quadratic
bias-corrected (q=2) Sharp Regression Discontinuity estimation and high-throughput
bandwidth / placebo cutoff sweeps.

Supported kernels (branchless 128-bit NEON 2xFP64):
  0 = Triangular, 1 = Epanechnikov, 2 = Uniform
Supported variance-covariance estimators:
  0 = HC2, 1 = HC3, 2 = Nearest-Neighbor (CCT default, nnmatch), 3 = HC0, 4 = HC1
"""

from __future__ import annotations

import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    SYS_WRITE,
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_u64_subroutine,
    emit_write_file_subroutine,
    emit_write_literal,
)

MAGIC_IN = 0x52445242494E3031
MAGIC_OUT = 0x524452424F555431


def emit_print_f64_15_subroutine(asm: Arm64Asm, fn_label: str = "_print_f64_15") -> None:
    """Print FP64 D0 with 15 fractional digits (or `nan` / `inf` / `-inf`) via raw SYS_write.

    Zero libc/snprintf. Preserves x19-x28, FP, LR. Clobbers x0-x16, d0-d3.
    """
    scale_lbl = f"{fn_label}_scale1e15"
    half_lbl = f"{fn_label}_half"
    nan_lbl = f"{fn_label}_str_nan"
    inf_lbl = f"{fn_label}_str_inf"
    ninf_lbl = f"{fn_label}_str_ninf"
    asm.add_f64_const(scale_lbl, 1_000_000_000_000_000.0)
    asm.add_f64_const(half_lbl, 0.5)
    asm.add_rodata(nan_lbl, b"nan", align=4)
    asm.add_rodata(inf_lbl, b"inf", align=4)
    asm.add_rodata(ninf_lbl, b"-inf", align=4)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)

    # Guard NaN explicitly (fcmp d0, d0 sets V=1 iff NaN)
    not_nan = f"{fn_label}_not_nan"
    done_lbl = f"{fn_label}_done"
    asm.fcmp_d(0, 0)
    asm.b_cond("vc", not_nan)
    asm.movz(0, 1)
    asm.adr(1, nan_lbl)
    asm.movz(2, 3)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b(done_lbl)

    # Guard +/-Inf (d0 - d0 == 0.0 iff finite)
    asm.label(not_nan)
    is_finite = f"{fn_label}_is_finite"
    is_ninf = f"{fn_label}_is_ninf"
    asm.fsub_d(1, 0, 0)
    asm.fcmp_d_zero(1)
    asm.b_cond("eq", is_finite)
    asm.fcmp_d_zero(0)
    asm.b_cond("lt", is_ninf)
    asm.movz(0, 1)
    asm.adr(1, inf_lbl)
    asm.movz(2, 3)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b(done_lbl)

    asm.label(is_ninf)
    asm.movz(0, 1)
    asm.adr(1, ninf_lbl)
    asm.movz(2, 4)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b(done_lbl)

    asm.label(is_finite)
    asm.movz(9, 0)  # sign flag
    asm.fcmp_d_zero(0)
    non_neg = f"{fn_label}_nonneg"
    asm.b_cond("ge", non_neg)
    asm.movz(9, 1)
    asm.fneg_d(0, 0)
    asm.label(non_neg)

    # int_part = floor(d0)
    asm.fcvtms_x_d(11, 0)
    asm.ucvtf_d_x(1, 11)
    asm.fsub_d(0, 0, 1)  # frac in [0, 1)

    asm.ldr_d_lit(1, scale_lbl)
    asm.ldr_d_lit(2, half_lbl)
    asm.fmadd_d(0, 0, 1, 2)  # frac * 1e15 + 0.5
    asm.fcvtzs_x_d(12, 0)  # rounded frac integer

    asm.mov_imm64(13, 1_000_000_000_000_000)
    no_carry = f"{fn_label}_nocarry"
    asm.cmp(12, 13)
    asm.b_cond("lo", no_carry)
    asm.movz(12, 0)
    asm.add_imm(11, 11, 1)
    asm.label(no_carry)

    asm.add_imm(14, SP, 63)
    asm.movz(15, 10)

    # 15 fractional digits
    asm.movz(8, 15)
    frac_loop = f"{fn_label}_frac"
    asm.label(frac_loop)
    asm.udiv(6, 12, 15)
    asm.msub(7, 6, 15, 12)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(12, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", frac_loop)

    # '.'
    asm.movz(7, 46)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)

    # integer digits
    int_loop = f"{fn_label}_int"
    asm.label(int_loop)
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.cbnz(11, int_loop)

    # optional '-'
    no_minus = f"{fn_label}_nominus"
    asm.cbz(9, no_minus)
    asm.movz(7, 45)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.label(no_minus)

    # SYS_write(1, x14, (SP+63)-x14)
    asm.add_imm(2, SP, 63)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.label(done_lbl)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_binary_search_subroutines(asm: Arm64Asm) -> None:
    """Emit `_lower_bound_f64` (first X[i] >= d0) and `_upper_bound_f64` (first X[i] > d0).

    Uses branchless `csel` + single bottom-tested loop branch (matching Clang `-O3`)
    with IEEE-754 NaN-safe FP condition codes (`mi` for `<`, `ls` for `<=`).

    Inputs:  x0 = X_ptr, x1 = lo, x2 = hi, d0 = val
    Output:  x0 = index in [lo, hi]
    Clobbers: x0-x4, d1. Preserves all callee-saved regs.
    """
    for name, cond_advance in (("_lower_bound_f64", "mi"), ("_upper_bound_f64", "ls")):
        asm.label(name)
        loop = f"{name}_loop"
        done = f"{name}_done"
        asm.cmp(1, 2)
        asm.b_cond("hs", done)
        asm.label(loop)
        asm.sub(3, 2, 1)
        asm.lsr_imm(3, 3, 1)
        asm.add(3, 1, 3)  # mid = lo + ((hi - lo) >> 1)
        asm.ldr_d_reg_lsl3(1, 0, 3)  # d1 = X[mid]
        asm.add_imm(4, 3, 1)  # x4 = mid + 1
        asm.fcmp_d(1, 0)
        asm.csel(1, 4, 1, cond_advance)  # lo = cond ? (mid + 1) : lo
        asm.csel(2, 2, 3, cond_advance)  # hi = cond ? hi : mid
        asm.cmp(1, 2)
        asm.b_cond("lo", loop)
        asm.label(done)
        asm.mov(0, 1)
        asm.ret()


def emit_kweight_scalar_subroutine(asm: Arm64Asm) -> None:
    """Scalar kernel weight evaluator `_kweight_scalar`.

    Inputs:  d0 = abs_d, d1 = inv_h, x0 = kernel (0=tri, 1=epa, 2=uni)
    Output:  d0 = K(|d|/h) / h
    Clobbers: d0-d3. Preserves all GP regs (including x0).
    """
    asm.label("_kweight_scalar")
    asm.fmul_d(2, 0, 1)  # d2 = u = abs_d * inv_h
    asm.ldr_d_lit(3, "c_one")
    asm.cbnz(0, "_kw_not_tri")
    # Triangular: max(1 - u, 0) * inv_h
    asm.fsub_d(0, 3, 2)
    asm.ldr_d_lit(3, "c_zero")
    asm.fmax_d(0, 0, 3)
    asm.fmul_d(0, 0, 1)
    asm.ret()

    asm.label("_kw_not_tri")
    asm.cmp_imm(0, 1)
    asm.b_cond("ne", "_kw_uni")
    # Epanechnikov: max(1 - u^2, 0) * 0.75 * inv_h
    asm.fmul_d(2, 2, 2)
    asm.fsub_d(0, 3, 2)
    asm.ldr_d_lit(3, "c_zero")
    asm.fmax_d(0, 0, 3)
    asm.ldr_d_lit(3, "c_075")
    asm.fmul_d(0, 0, 3)
    asm.fmul_d(0, 0, 1)
    asm.ret()

    asm.label("_kw_uni")
    # Uniform: (u <= 1.0) ? (0.5 * inv_h) : 0.0
    asm.fcmp_d(2, 3)
    asm.b_cond("gt", "_kw_uni_zero")
    asm.ldr_d_lit(3, "c_050")
    asm.fmul_d(0, 3, 1)
    asm.ret()
    asm.label("_kw_uni_zero")
    asm.ldr_d_lit(0, "c_zero")
    asm.ret()


def _emit_pass1_neon_accum(asm: Arm64Asm) -> None:
    """Emit the 19-instruction 128-bit NEON 2xFP64 14-moment accumulation block.

    Expects:
      v1 = Y[i:i+2], v2 = d[i:i+2], v4 = wh[i:i+2], v5 = wb[i:i+2]
    Accumulates into:
      v16..v21 = Sh0, Sh1, Sh2, Sh3, Th0, Th1
      v22..v29 = Sb0, Sb1, Sb2, Sb3, Sb4, Tb0, Tb1, Tb2
    Clobbers: v6..v10
    """
    asm.fmul_2d(6, 2, 2)    # d2 = d * d
    asm.fmul_2d(7, 4, 2)    # wh_d = wh * d
    asm.fmul_2d(8, 4, 6)    # wh_d2 = wh * d2
    asm.fmul_2d(9, 5, 2)    # wb_d = wb * d
    asm.fmul_2d(10, 5, 6)   # wb_d2 = wb * d2

    asm.fadd_2d(16, 16, 4)  # Sh0 += wh
    asm.fadd_2d(17, 17, 7)  # Sh1 += wh_d
    asm.fadd_2d(18, 18, 8)  # Sh2 += wh_d2
    asm.fmla_2d(19, 8, 2)   # Sh3 += wh_d2 * d
    asm.fmla_2d(20, 4, 1)   # Th0 += wh * y
    asm.fmla_2d(21, 7, 1)   # Th1 += wh_d * y

    asm.fadd_2d(22, 22, 5)  # Sb0 += wb
    asm.fadd_2d(23, 23, 9)  # Sb1 += wb_d
    asm.fadd_2d(24, 24, 10) # Sb2 += wb_d2
    asm.fmla_2d(25, 10, 2)  # Sb3 += wb_d2 * d
    asm.fmla_2d(26, 10, 6)  # Sb4 += wb_d2 * d2
    asm.fmla_2d(27, 5, 1)   # Tb0 += wb * y
    asm.fmla_2d(28, 9, 1)   # Tb1 += wb_d * y
    asm.fmla_2d(29, 10, 1)  # Tb2 += wb_d2 * y


def _emit_neon_kweight_pair(asm: Arm64Asm, kernel_id: int) -> None:
    """Compute 2-wide NEON wh (v4) and wb (v5) from v3=|d|.

    Expects:
      v3  = |d|
      v12 = dup(inv_h)
      v13 = dup(inv_b)
      v14 = 0.0
      v31 = dup(1.0)
      kernel_id == 1 (Epa): v11 = dup(0.75 * inv_h), v15 = dup(0.75 * inv_b)
      kernel_id == 2 (Uni): v11 = dup(0.50 * inv_h), v15 = dup(0.50 * inv_b)
    """
    if kernel_id == 0:  # Triangular
        asm.fmul_2d(4, 3, 12)   # uh
        asm.fmul_2d(5, 3, 13)   # ub
        asm.fsub_2d(4, 31, 4)   # 1 - uh
        asm.fsub_2d(5, 31, 5)   # 1 - ub
        asm.fmax_2d(4, 4, 14)   # max(1 - uh, 0)
        asm.fmax_2d(5, 5, 14)   # max(1 - ub, 0)
        asm.fmul_2d(4, 4, 12)   # wh
        asm.fmul_2d(5, 5, 13)   # wb
    elif kernel_id == 1:  # Epanechnikov
        asm.fmul_2d(4, 3, 12)   # uh
        asm.fmul_2d(5, 3, 13)   # ub
        asm.fmul_2d(4, 4, 4)    # uh^2
        asm.fmul_2d(5, 5, 5)    # ub^2
        asm.fsub_2d(4, 31, 4)   # 1 - uh^2
        asm.fsub_2d(5, 31, 5)   # 1 - ub^2
        asm.fmax_2d(4, 4, 14)   # max(1 - uh^2, 0)
        asm.fmax_2d(5, 5, 14)   # max(1 - ub^2, 0)
        asm.fmul_2d(4, 4, 11)   # * (0.75 * inv_h)
        asm.fmul_2d(5, 5, 15)   # * (0.75 * inv_b)
    else:  # Uniform
        asm.fmul_2d(4, 3, 12)   # uh
        asm.fmul_2d(5, 3, 13)   # ub
        asm.fcmge_2d(4, 31, 4)  # mask: 1.0 >= uh
        asm.fcmge_2d(5, 31, 5)  # mask: 1.0 >= ub
        asm.and_v16b(4, 4, 11)  # mask & (0.5 * inv_h)
        asm.and_v16b(5, 5, 15)  # mask & (0.5 * inv_b)


def emit_solve_side_subroutine(asm: Arm64Asm) -> None:
    """Emit `_solve_side`: full 128-bit NEON one-side RD moment + Cholesky + VCE solver.

    Inputs:
      x0 = X_ptr
      x1 = Y_ptr
      x2 = lo (initial lower bound on side)
      x3 = hi (initial upper bound on side)
      x4 = query_ptr
      x5 = side (0 = left, 1 = right)
      x6 = out_ptr (40 bytes: double mu_cl, mu_bc, v_cl, v_rb; uint64 n_h)

    Stack layout (total 512 bytes, 16-byte aligned):
      SP + 0   .. 335 : workspace (pre-dup'd 16-byte vectors & scalars)
      SP + 336 .. 399 : saved d8..d15 (8 x 8 = 64 bytes)
      SP + 400 .. 495 : saved x19..x28, FP, LR (12 x 8 = 96 bytes)
    """
    # Workspace offsets (all 16-byte aligned where used with ldr_q/str_q)
    W_C = 0          # dup(c)       [16B]
    W_INVH = 16      # dup(inv_h)   [16B]
    W_INVB = 32      # dup(inv_b)   [16B]
    W_KS_H = 48      # dup(kscale*inv_h) [16B]
    W_KS_B = 64      # dup(kscale*inv_b) [16B]
    W_TWO_IP01 = 80  # dup(2*ip01)  [16B]
    W_A0 = 96        # dup(a0)      [16B]
    W_A1 = 112       # dup(a1)      [16B]
    W_A2 = 128       # dup(a2)      [16B]
    W_A3 = 144       # dup(a3)      [16B]
    W_A4 = 160       # dup(a4)      [16B]
    W_IP00 = 176     # scalar [8B]
    W_IP01 = 184     # scalar [8B]
    W_IP11 = 192     # scalar [8B]
    W_BP0 = 200      # scalar [8B]
    W_BP1 = 208      # scalar [8B]
    W_BQ0 = 216      # scalar [8B]
    W_BQ1 = 224      # scalar [8B]
    W_BQ2 = 232      # scalar [8B]
    W_GAMMA = 240    # scalar [8B]
    W_IQ02 = 248     # scalar [8B]
    W_IQ12 = 256     # scalar [8B]
    W_IQ22 = 264     # scalar [8B]
    W_HVAL = 272     # scalar [8B]
    W_BVAL = 280     # scalar [8B]
    W_NH = 288       # uint64 [8B]
    W_NEFF = 296     # uint64 [8B]
    W_INVDMAX = 304  # scalar [8B]
    W_SIDE = 312     # uint64 [8B]

    asm.label("_solve_side")
    asm.sub_imm(SP, SP, 512)
    asm.stp(FP, LR, SP, 496)
    asm.stp(19, 20, SP, 480)
    asm.stp(21, 22, SP, 464)
    asm.stp(23, 24, SP, 448)
    asm.stp(25, 26, SP, 432)
    asm.stp(27, 28, SP, 416)
    asm.stp_d(8, 9, SP, 336)
    asm.stp_d(10, 11, SP, 352)
    asm.stp_d(12, 13, SP, 368)
    asm.stp_d(14, 15, SP, 384)

    # Callee-saved assignments inside _solve_side:
    #   x19 = X_ptr, x20 = Y_ptr, x21 = lo, x22 = hi
    #   x23 = out_ptr, x24 = kernel, x25 = vce, x26 = nnmatch
    asm.mov(19, 0)
    asm.mov(20, 1)
    asm.mov(21, 2)
    asm.mov(22, 3)
    asm.mov(23, 6)
    asm.str(5, SP, W_SIDE)

    # Load query fields: c=[0], h_l=[8], h_r=[16], b_l=[24], b_r=[32], kernel=[40], vce=[48], nnmatch=[56]
    asm.ldr_d(8, 4, 0)    # d8 = c
    asm.cbnz(5, "_ss_right_hb")
    asm.ldr_d(9, 4, 8)    # d9 = h_l
    asm.ldr_d(10, 4, 24)  # d10 = b_l
    asm.b("_ss_hb_done")
    asm.label("_ss_right_hb")
    asm.ldr_d(9, 4, 16)   # d9 = h_r
    asm.ldr_d(10, 4, 32)  # d10 = b_r
    asm.label("_ss_hb_done")

    asm.ldr(24, 4, 40)    # x24 = kernel
    asm.ldr(25, 4, 48)    # x25 = vce
    asm.ldr(26, 4, 56)    # x26 = nnmatch

    # Default n_h = 0 in case bandwidths/cutoff are invalid
    asm.movz(0, 0)
    asm.str(0, SP, W_NH)

    # Validate finite c, and finite positive h > 0, b > 0
    asm.fsub_d(0, 8, 8)
    asm.fcmp_d_zero(0)
    asm.b_cond("ne", "_ss_degenerate")
    asm.fsub_d(0, 9, 9)
    asm.fcmp_d_zero(0)
    asm.b_cond("ne", "_ss_degenerate")
    asm.fcmp_d_zero(9)
    asm.b_cond("le", "_ss_degenerate")
    asm.fsub_d(0, 10, 10)
    asm.fcmp_d_zero(0)
    asm.b_cond("ne", "_ss_degenerate")
    asm.fcmp_d_zero(10)
    asm.b_cond("le", "_ss_degenerate")

    asm.str_d(9, SP, W_HVAL)
    asm.str_d(10, SP, W_BVAL)

    asm.ldr_d_lit(0, "c_one")
    asm.fdiv_d(11, 0, 9)   # d11 = inv_h = 1.0 / h
    asm.fdiv_d(12, 0, 10)  # d12 = inv_b = 1.0 / b
    asm.fmax_d(13, 9, 10)  # d13 = dmax = max(h, b)
    asm.fdiv_d(13, 0, 13)  # d13 = inv_dmax = 1.0 / dmax
    asm.str_d(13, SP, W_INVDMAX)

    # Store dup'd 16-byte vectors for c, inv_h, inv_b
    asm.dup_2d_elem0(0, 8)
    asm.str_q(0, SP, W_C)
    asm.dup_2d_elem0(0, 11)
    asm.str_q(0, SP, W_INVH)
    asm.dup_2d_elem0(0, 12)
    asm.str_q(0, SP, W_INVB)

    # Precompute kernel-scaled inv_h/inv_b for Epa (0.75) and Uni (0.50)
    asm.ldr_d_lit(0, "c_075")
    asm.cmp_imm(24, 1)
    asm.b_cond("eq", "_ss_ks_ready")
    asm.ldr_d_lit(0, "c_050")
    asm.label("_ss_ks_ready")
    asm.fmul_d(1, 0, 11)
    asm.dup_2d_elem0(1, 1)
    asm.str_q(1, SP, W_KS_H)
    asm.fmul_d(2, 0, 12)
    asm.dup_2d_elem0(2, 2)
    asm.str_q(2, SP, W_KS_B)

    # --- Step B: Trim exact endpoints of [lo, hi) where kweight(|X-c|, inv_dmax, kernel) <= 0 ---
    asm.mov(0, 24)  # x0 = kernel (preserved by _kweight_scalar)
    asm.label("_ss_trim_lo")
    asm.cmp(21, 22)
    asm.b_cond("hs", "_ss_trim_hi")
    asm.ldr_d_reg_lsl3(0, 19, 21)
    asm.fsub_d(0, 0, 8)
    asm.fabs_d(0, 0)
    asm.fmov_d(1, 13)  # inv_dmax
    asm.bl("_kweight_scalar")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_ss_trim_hi")
    asm.add_imm(21, 21, 1)
    asm.b("_ss_trim_lo")

    asm.label("_ss_trim_hi")
    asm.cmp(22, 21)
    asm.b_cond("ls", "_ss_trim_done")
    asm.sub_imm(1, 22, 1)
    asm.ldr_d_reg_lsl3(0, 19, 1)
    asm.fsub_d(0, 0, 8)
    asm.fabs_d(0, 0)
    asm.fmov_d(1, 13)  # inv_dmax
    asm.mov(0, 24)
    asm.bl("_kweight_scalar")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_ss_trim_done")
    asm.sub_imm(22, 22, 1)
    asm.b("_ss_trim_hi")

    asm.label("_ss_trim_done")
    asm.sub(27, 22, 21)  # x27 = neff = hi - lo
    asm.str(27, SP, W_NEFF)

    # --- Compute exact n_h in O(log N) via binary search + exact kweight boundary adjustment ---
    asm.ldr(5, SP, W_SIDE)
    asm.cbnz(5, "_ss_nh_right")
    # Left side: active h indices are in [idx_h, hi) where X[idx_h] >= c - h
    asm.fsub_d(0, 8, 9)  # c - h
    asm.mov(0, 19)
    asm.mov(1, 21)
    asm.mov(2, 22)
    asm.bl("_lower_bound_f64")  # x0 = idx_h
    asm.mov(28, 0)
    # Adjust idx_h: retreat while idx_h > lo and kw(|X[idx_h-1]-c|, inv_h) > 0
    asm.label("_ss_nh_l_back")
    asm.cmp(28, 21)
    asm.b_cond("ls", "_ss_nh_l_fwd")
    asm.sub_imm(1, 28, 1)
    asm.ldr_d_reg_lsl3(0, 19, 1)
    asm.fsub_d(0, 0, 8)
    asm.fabs_d(0, 0)
    asm.fmov_d(1, 11)
    asm.mov(0, 24)
    asm.bl("_kweight_scalar")
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_ss_nh_l_fwd")
    asm.sub_imm(28, 28, 1)
    asm.b("_ss_nh_l_back")
    # Advance while idx_h < hi and kw(|X[idx_h]-c|, inv_h) <= 0
    asm.label("_ss_nh_l_fwd")
    asm.cmp(28, 22)
    asm.b_cond("hs", "_ss_nh_l_calc")
    asm.ldr_d_reg_lsl3(0, 19, 28)
    asm.fsub_d(0, 0, 8)
    asm.fabs_d(0, 0)
    asm.fmov_d(1, 11)
    asm.mov(0, 24)
    asm.bl("_kweight_scalar")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_ss_nh_l_calc")
    asm.add_imm(28, 28, 1)
    asm.b("_ss_nh_l_fwd")
    asm.label("_ss_nh_l_calc")
    asm.sub(28, 22, 28)  # n_h = hi - idx_h
    asm.b("_ss_nh_store")

    # Right side: active h indices are in [lo, idx_h) where X[idx_h-1] <= c + h
    asm.label("_ss_nh_right")
    asm.fadd_d(0, 8, 9)  # c + h
    asm.mov(0, 19)
    asm.mov(1, 21)
    asm.mov(2, 22)
    asm.bl("_upper_bound_f64")  # x0 = idx_h
    asm.mov(28, 0)
    # Advance while idx_h < hi and kw(|X[idx_h]-c|, inv_h) > 0
    asm.label("_ss_nh_r_fwd")
    asm.cmp(28, 22)
    asm.b_cond("hs", "_ss_nh_r_back")
    asm.ldr_d_reg_lsl3(0, 19, 28)
    asm.fsub_d(0, 0, 8)
    asm.fabs_d(0, 0)
    asm.fmov_d(1, 11)
    asm.mov(0, 24)
    asm.bl("_kweight_scalar")
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_ss_nh_r_back")
    asm.add_imm(28, 28, 1)
    asm.b("_ss_nh_r_fwd")
    # Retreat while idx_h > lo and kw(|X[idx_h-1]-c|, inv_h) <= 0
    asm.label("_ss_nh_r_back")
    asm.cmp(28, 21)
    asm.b_cond("ls", "_ss_nh_r_calc")
    asm.sub_imm(1, 28, 1)
    asm.ldr_d_reg_lsl3(0, 19, 1)
    asm.fsub_d(0, 0, 8)
    asm.fabs_d(0, 0)
    asm.fmov_d(1, 11)
    asm.mov(0, 24)
    asm.bl("_kweight_scalar")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_ss_nh_r_calc")
    asm.sub_imm(28, 28, 1)
    asm.b("_ss_nh_r_back")
    asm.label("_ss_nh_r_calc")
    asm.sub(28, 28, 21)  # n_h = idx_h - lo

    asm.label("_ss_nh_store")
    asm.str(28, SP, W_NH)

    # Compute exact n_b (when b >= h, n_b == neff; when h > b, binary search on b)
    asm.fcmp_d(10, 9)
    asm.b_cond("lt", "_ss_nb_calc")
    asm.mov(0, 27)
    asm.b("_ss_support_chk")

    asm.label("_ss_nb_calc")
    asm.ldr(5, SP, W_SIDE)
    asm.cbnz(5, "_ss_nb_right")
    asm.fsub_d(0, 8, 10)  # c - b
    asm.mov(0, 19)
    asm.mov(1, 21)
    asm.mov(2, 22)
    asm.bl("_lower_bound_f64")
    asm.mov(14, 0)
    asm.label("_ss_nb_l_back")
    asm.cmp(14, 21)
    asm.b_cond("ls", "_ss_nb_l_fwd")
    asm.sub_imm(1, 14, 1)
    asm.ldr_d_reg_lsl3(0, 19, 1)
    asm.fsub_d(0, 0, 8)
    asm.fabs_d(0, 0)
    asm.fmov_d(1, 12)
    asm.mov(0, 24)
    asm.bl("_kweight_scalar")
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_ss_nb_l_fwd")
    asm.sub_imm(14, 14, 1)
    asm.b("_ss_nb_l_back")
    asm.label("_ss_nb_l_fwd")
    asm.cmp(14, 22)
    asm.b_cond("hs", "_ss_nb_l_calc")
    asm.ldr_d_reg_lsl3(0, 19, 14)
    asm.fsub_d(0, 0, 8)
    asm.fabs_d(0, 0)
    asm.fmov_d(1, 12)
    asm.mov(0, 24)
    asm.bl("_kweight_scalar")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_ss_nb_l_calc")
    asm.add_imm(14, 14, 1)
    asm.b("_ss_nb_l_fwd")
    asm.label("_ss_nb_l_calc")
    asm.sub(0, 22, 14)
    asm.b("_ss_support_chk")

    asm.label("_ss_nb_right")
    asm.fadd_d(0, 8, 10)  # c + b
    asm.mov(0, 19)
    asm.mov(1, 21)
    asm.mov(2, 22)
    asm.bl("_upper_bound_f64")
    asm.mov(14, 0)
    asm.label("_ss_nb_r_fwd")
    asm.cmp(14, 22)
    asm.b_cond("hs", "_ss_nb_r_back")
    asm.ldr_d_reg_lsl3(0, 19, 14)
    asm.fsub_d(0, 0, 8)
    asm.fabs_d(0, 0)
    asm.fmov_d(1, 12)
    asm.mov(0, 24)
    asm.bl("_kweight_scalar")
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_ss_nb_r_back")
    asm.add_imm(14, 14, 1)
    asm.b("_ss_nb_r_fwd")
    asm.label("_ss_nb_r_back")
    asm.cmp(14, 21)
    asm.b_cond("ls", "_ss_nb_r_calc")
    asm.sub_imm(1, 14, 1)
    asm.ldr_d_reg_lsl3(0, 19, 1)
    asm.fsub_d(0, 0, 8)
    asm.fabs_d(0, 0)
    asm.fmov_d(1, 12)
    asm.mov(0, 24)
    asm.bl("_kweight_scalar")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_ss_nb_r_calc")
    asm.sub_imm(14, 14, 1)
    asm.b("_ss_nb_r_back")
    asm.label("_ss_nb_r_calc")
    asm.sub(0, 14, 21)

    # Guard sufficient local support: n_h >= 2, n_b >= 3; for HC1 (vce==4): n_h >= 3, neff >= 4
    asm.label("_ss_support_chk")
    asm.cmp_imm(28, 2)
    asm.b_cond("lo", "_ss_degenerate")
    asm.cmp_imm(0, 3)
    asm.b_cond("lo", "_ss_degenerate")
    asm.cmp_imm(25, 4)
    asm.b_cond("ne", "_ss_support_ok")
    asm.cmp_imm(28, 3)
    asm.b_cond("lo", "_ss_degenerate")
    asm.cmp_imm(27, 4)
    asm.b_cond("lo", "_ss_degenerate")
    asm.label("_ss_support_ok")

    # =========================================================================
    # STEP C: PASS 1 — HOISTED-KERNEL 128-BIT NEON (2 x FP64) 14-MOMENT LOOP
    # =========================================================================
    # Zero all 14 vector accumulators v16..v29 via zero-dependency movi.2d #0
    for vr in range(16, 30):
        asm.movi_2d_zero(vr)

    asm.ldr_q(30, SP, W_C)       # v30 = dup(c)
    asm.ldr_q_lit(31, "v_one")   # v31 = dup(1.0)
    asm.ldr_q(12, SP, W_INVH)    # v12 = dup(inv_h)
    asm.ldr_q(13, SP, W_INVB)    # v13 = dup(inv_b)
    asm.movi_2d_zero(14)         # v14 = dup(0.0)
    asm.ldr_q(11, SP, W_KS_H)    # v11 = dup(kscale * inv_h)
    asm.ldr_q(15, SP, W_KS_B)    # v15 = dup(kscale * inv_b)

    # x1 = &X[lo], x2 = &Y[lo], x3 = neff >> 1 (number of 2-element NEON pairs)
    asm.add(1, 19, 21, shift_lsl=3)
    asm.add(2, 20, 21, shift_lsl=3)
    asm.lsr_imm(3, 27, 1)
    asm.cbz(3, "_p1_reduce")

    asm.cbnz(24, "_p1_chk_epa")
    # --- Kernel 0: Triangular NEON loop ---
    asm.label("_p1_tri_loop")
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(1, 2, 16)
    asm.fsub_2d(2, 0, 30)
    asm.fabs_2d(3, 2)
    _emit_neon_kweight_pair(asm, 0)
    _emit_pass1_neon_accum(asm)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_p1_tri_loop")
    asm.b("_p1_reduce")

    # --- Kernel 1: Epanechnikov NEON loop ---
    asm.label("_p1_chk_epa")
    asm.cmp_imm(24, 1)
    asm.b_cond("ne", "_p1_uni_loop")
    asm.label("_p1_epa_loop")
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(1, 2, 16)
    asm.fsub_2d(2, 0, 30)
    asm.fabs_2d(3, 2)
    _emit_neon_kweight_pair(asm, 1)
    _emit_pass1_neon_accum(asm)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_p1_epa_loop")
    asm.b("_p1_reduce")

    # --- Kernel 2: Uniform NEON loop ---
    asm.label("_p1_uni_loop")
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(1, 2, 16)
    asm.fsub_2d(2, 0, 30)
    asm.fabs_2d(3, 2)
    _emit_neon_kweight_pair(asm, 2)
    _emit_pass1_neon_accum(asm)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_p1_uni_loop")

    # Horizontal reduction of all 14 NEON 2D accumulators -> scalar FP64 in d16..d29
    asm.label("_p1_reduce")
    for vr in range(16, 30):
        asm.faddp_d(vr, vr)

    # Scalar tail if neff is odd (x27 & 1)
    asm.tbz(27, 0, "_p1_done")
    asm.sub_imm(4, 22, 1)          # idx = hi - 1
    asm.ldr_d_reg_lsl3(0, 19, 4)   # d0 = X[hi-1]
    asm.ldr_d_reg_lsl3(15, 20, 4)  # d15 = Y[hi-1]
    asm.ldr_d(8, SP, W_C)          # d8 = c
    asm.fsub_d(6, 0, 8)            # d6 = d = X - c
    asm.fabs_d(7, 6)               # d7 = |d|
    asm.mov(0, 24)
    asm.fmov_d(0, 7)
    asm.ldr_d(1, SP, W_INVH)
    asm.bl("_kweight_scalar")
    asm.fmov_d(4, 0)               # d4 = wh
    asm.fmov_d(0, 7)
    asm.ldr_d(1, SP, W_INVB)
    asm.bl("_kweight_scalar")
    asm.fmov_d(5, 0)               # d5 = wb

    asm.fmul_d(8, 6, 6)            # d8 = d^2
    asm.fmul_d(9, 4, 6)            # d9 = wh*d
    asm.fmul_d(10, 4, 8)           # d10 = wh*d^2
    asm.fmul_d(11, 5, 6)           # d11 = wb*d
    asm.fmul_d(12, 5, 8)           # d12 = wb*d^2

    asm.fadd_d(16, 16, 4)
    asm.fadd_d(17, 17, 9)
    asm.fadd_d(18, 18, 10)
    asm.fmadd_d(19, 10, 6, 19)
    asm.fmadd_d(20, 4, 15, 20)
    asm.fmadd_d(21, 9, 15, 21)

    asm.fadd_d(22, 22, 5)
    asm.fadd_d(23, 23, 11)
    asm.fadd_d(24, 24, 12)
    asm.fmadd_d(25, 12, 6, 25)
    asm.fmadd_d(26, 12, 8, 26)
    asm.fmadd_d(27, 5, 15, 27)
    asm.fmadd_d(28, 11, 15, 28)
    asm.fmadd_d(29, 12, 15, 29)

    asm.label("_p1_done")

    # =========================================================================
    # STEP D: EXACT 2x2 INVERSE & 3x3 CHOLESKY INVERSE + CCT BIAS CORRECTION
    # =========================================================================
    # Currently:
    #   d16=Sh0, d17=Sh1, d18=Sh2, d19=Sh3, d20=Th0, d21=Th1
    #   d22=Sb0, d23=Sb1, d24=Sb2, d25=Sb3, d26=Sb4, d27=Tb0, d28=Tb1, d29=Tb2
    #
    # 2x2 inverse of G_p with singularity / conditioning guards:
    asm.ldr_d_lit(15, "c_det_eps")
    asm.fcmp_d(16, 15)
    asm.b_cond("le", "_ss_degenerate")
    asm.fmul_d(14, 16, 18)         # d14 = Sh0 * Sh2
    asm.fmsub_d(0, 17, 17, 14)     # detp = Sh0*Sh2 - Sh1^2
    asm.fcmp_d(0, 15)
    asm.b_cond("le", "_ss_degenerate")
    asm.ldr_d_lit(1, "c_rel_eps")
    asm.fmul_d(1, 1, 14)
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_ss_degenerate")

    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(0, 1, 0)            # inv_detp
    asm.fmul_d(2, 18, 0)           # d2 = ip00 = Sh2 * inv_detp
    asm.fneg_d(3, 17)
    asm.fmul_d(3, 3, 0)            # d3 = ip01 = -Sh1 * inv_detp
    asm.fmul_d(4, 16, 0)           # d4 = ip11 = Sh0 * inv_detp

    asm.str_d(2, SP, W_IP00)
    asm.str_d(3, SP, W_IP01)
    asm.str_d(4, SP, W_IP11)
    asm.fadd_d(5, 3, 3)            # 2 * ip01
    asm.dup_2d_elem0(5, 5)
    asm.str_q(5, SP, W_TWO_IP01)

    # bp0 = ip00*Th0 + ip01*Th1; bp1 = ip01*Th0 + ip11*Th1
    asm.fmul_d(5, 2, 20)
    asm.fmadd_d(5, 3, 21, 5)       # d5 = bp0 = mu_cl
    asm.fmul_d(6, 3, 20)
    asm.fmadd_d(6, 4, 21, 6)       # d6 = bp1
    asm.str_d(5, SP, W_BP0)
    asm.str_d(6, SP, W_BP1)
    asm.str_d(5, 23, 0)            # out->mu_cl = bp0

    # gamma = ip00*Sh2 + ip01*Sh3
    asm.fmul_d(7, 2, 18)
    asm.fmadd_d(7, 3, 19, 7)       # d7 = gamma
    asm.str_d(7, SP, W_GAMMA)

    # 3x3 Cholesky inverse of G_q (Sb0=d22, Sb1=d23, Sb2=d24, Sb3=d25, Sb4=d26) with pivot guards
    asm.ldr_d_lit(15, "c_det_eps")
    asm.fcmp_d(22, 15)
    asm.b_cond("le", "_ss_degenerate")
    asm.fsqrt_d(8, 22)             # d8 = L00 = sqrt(Sb0)
    asm.fdiv_d(9, 23, 8)           # d9 = L10 = Sb1 / L00
    asm.fdiv_d(10, 24, 8)          # d10 = L20 = Sb2 / L00

    asm.fmsub_d(11, 9, 9, 24)      # p1 = Sb2 - L10^2
    asm.fcmp_d(11, 15)
    asm.b_cond("le", "_ss_degenerate")
    asm.ldr_d_lit(1, "c_rel_eps")
    asm.fmul_d(1, 1, 24)
    asm.fcmp_d(11, 1)
    asm.b_cond("le", "_ss_degenerate")
    asm.fsqrt_d(11, 11)            # d11 = L11

    asm.fmsub_d(12, 10, 9, 25)     # Sb3 - L20*L10
    asm.fdiv_d(12, 12, 11)         # d12 = L21

    asm.fmsub_d(13, 10, 10, 26)    # Sb4 - L20^2
    asm.fmsub_d(13, 12, 12, 13)    # p2 = Sb4 - L20^2 - L21^2
    asm.fcmp_d(13, 15)
    asm.b_cond("le", "_ss_degenerate")
    asm.ldr_d_lit(1, "c_rel_eps")
    asm.fmul_d(1, 1, 26)
    asm.fcmp_d(13, 1)
    asm.b_cond("le", "_ss_degenerate")
    asm.fsqrt_d(13, 13)            # d13 = L22

    # Invert lower triangular L:
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(0, 1, 8)            # d0 = I00 = 1 / L00
    asm.fdiv_d(2, 1, 11)           # d2 = I11 = 1 / L11
    asm.fdiv_d(3, 1, 13)           # d3 = I22 = 1 / L22

    # I10 = -L10 * I00 * I11
    asm.fmul_d(4, 9, 0)
    asm.fmul_d(4, 4, 2)
    asm.fneg_d(4, 4)               # d4 = I10

    # I21 = -L21 * I11 * I22
    asm.fmul_d(6, 12, 2)
    asm.fmul_d(6, 6, 3)
    asm.fneg_d(6, 6)               # d6 = I21

    # I20 = -(L20*I00 + L21*I10) * I22
    asm.fmul_d(14, 10, 0)
    asm.fmadd_d(14, 12, 4, 14)
    asm.fmul_d(14, 14, 3)
    asm.fneg_d(14, 14)             # d14 = I20

    # G_q^{-1} = L^{-T} L^{-1}:
    # d0=I00, d2=I11, d3=I22, d4=I10, d6=I21, d14=I20
    # iq00 = I00^2 + I10^2 + I20^2
    asm.fmul_d(15, 0, 0)
    asm.fmadd_d(15, 4, 4, 15)
    asm.fmadd_d(15, 14, 14, 15)    # d15 = iq00

    # iq01 = I10*I11 + I20*I21
    asm.fmul_d(16, 4, 2)
    asm.fmadd_d(16, 14, 6, 16)     # d16 = iq01

    # iq02 = I20*I22
    asm.fmul_d(17, 14, 3)          # d17 = iq02

    # iq11 = I11^2 + I21^2
    asm.fmul_d(18, 2, 2)
    asm.fmadd_d(18, 6, 6, 18)      # d18 = iq11

    # iq12 = I21*I22
    asm.fmul_d(19, 6, 3)           # d19 = iq12

    # iq22 = I22^2
    asm.fmul_d(20, 3, 3)           # d20 = iq22

    # bq = invG_q * Tb (Tb0=d27, Tb1=d28, Tb2=d29)
    asm.fmul_d(21, 15, 27)
    asm.fmadd_d(21, 16, 28, 21)
    asm.fmadd_d(21, 17, 29, 21)    # d21 = bq0

    asm.fmul_d(22, 16, 27)
    asm.fmadd_d(22, 18, 28, 22)
    asm.fmadd_d(22, 19, 29, 22)    # d22 = bq1

    asm.fmul_d(23, 17, 27)
    asm.fmadd_d(23, 19, 28, 23)
    asm.fmadd_d(23, 20, 29, 23)    # d23 = bq2

    # mu_bc = bp0 - bq2 * gamma (bp0=d5, gamma=d7)
    asm.fmsub_d(24, 23, 7, 5)
    asm.str_d(24, 23, 8)           # out->mu_bc

    # Store n_h
    asm.ldr(0, SP, W_NH)
    asm.str(0, 23, 32)             # out->n_h

    # Save bq0..bq2, iq02, iq12, iq22, and pre-duplicated a0..a4 to workspace
    asm.str_d(21, SP, W_BQ0)
    asm.str_d(22, SP, W_BQ1)
    asm.str_d(23, SP, W_BQ2)
    asm.str_d(17, SP, W_IQ02)
    asm.str_d(19, SP, W_IQ12)
    asm.str_d(20, SP, W_IQ22)

    # a0 = iq00
    asm.dup_2d_elem0(0, 15)
    asm.str_q(0, SP, W_A0)
    # a1 = 2*iq01
    asm.fadd_d(0, 16, 16)
    asm.dup_2d_elem0(0, 0)
    asm.str_q(0, SP, W_A1)
    # a2 = iq11 + 2*iq02
    asm.fadd_d(0, 17, 17)
    asm.fadd_d(0, 0, 18)
    asm.dup_2d_elem0(0, 0)
    asm.str_q(0, SP, W_A2)
    # a3 = 2*iq12
    asm.fadd_d(0, 19, 19)
    asm.dup_2d_elem0(0, 0)
    asm.str_q(0, SP, W_A3)
    # a4 = iq22
    asm.dup_2d_elem0(0, 20)
    asm.str_q(0, SP, W_A4)

    # =========================================================================
    # STEP E: PASS 2 — VARIANCE SANDWICH (NN OR 128-BIT NEON HC0/HC1/HC2/HC3)
    # =========================================================================
    asm.cmp_imm(25, 2)
    asm.b_cond("eq", "_p2_nn")

    # --- 128-bit NEON Variance Sandwich for HC0 (3), HC1 (4), HC2 (0), HC3 (1) ---
    asm.movi_2d_zero(28)      # v28 = V_cl accumulator
    asm.movi_2d_zero(29)      # v29 = V_rb accumulator

    # Broadcast invariant regression constants into v16..v27, v30..v31
    asm.ldr_q(30, SP, W_C)
    asm.ldr_q_lit(31, "v_one")
    asm.ldr_q(12, SP, W_INVH)
    asm.ldr_q(13, SP, W_INVB)
    asm.movi_2d_zero(14)       # v14 = 0.0
    asm.ldr_q(11, SP, W_KS_H)
    asm.ldr_q(15, SP, W_KS_B)

    asm.ldr_d(16, SP, W_IP00); asm.dup_2d_elem0(16, 16)
    asm.ldr_d(17, SP, W_IP01); asm.dup_2d_elem0(17, 17)
    asm.ldr_d(18, SP, W_GAMMA); asm.dup_2d_elem0(18, 18)
    asm.ldr_d(19, SP, W_IQ02); asm.dup_2d_elem0(19, 19)
    asm.ldr_d(20, SP, W_IQ12); asm.dup_2d_elem0(20, 20)
    asm.ldr_d(21, SP, W_IQ22); asm.dup_2d_elem0(21, 21)
    asm.ldr_d(22, SP, W_BP0);  asm.dup_2d_elem0(22, 22)
    asm.ldr_d(23, SP, W_BP1);  asm.dup_2d_elem0(23, 23)
    asm.ldr_d(24, SP, W_BQ0);  asm.dup_2d_elem0(24, 24)
    asm.ldr_d(25, SP, W_BQ1);  asm.dup_2d_elem0(25, 25)
    asm.ldr_d(26, SP, W_BQ2);  asm.dup_2d_elem0(26, 26)
    asm.ldr_d(27, SP, W_IP11); asm.dup_2d_elem0(27, 27)

    asm.add(1, 19, 21, shift_lsl=3)  # x1 = &X[lo]
    asm.add(2, 20, 21, shift_lsl=3)  # x2 = &Y[lo]
    asm.lsr_imm(3, 27, 1)            # x3 = neff >> 1
    asm.cbz(3, "_p2_hc_reduce")

    def _emit_hc_kernel_loop(tag: str, kernel_id: int, do_lev: bool, do_hc3: bool) -> None:
        loop_lbl = f"_p2_hc_{tag}_loop"
        # Hoist v_hfloor (and W_TWO_IP01 for Tri where v11/v15 are unused) outside inner loop
        hfloor_reg: int | None = None
        two_ip01_reg: int | None = None
        if do_lev:
            if kernel_id == 0:
                asm.ldr_q_lit(11, "v_hfloor")
                asm.ldr_q(15, SP, W_TWO_IP01)
                hfloor_reg = 11
                two_ip01_reg = 15
            elif kernel_id == 2:
                asm.ldr_q_lit(14, "v_hfloor")
                hfloor_reg = 14

        asm.label(loop_lbl)
        asm.ldr_q_post(0, 1, 16)   # v0 = X
        asm.ldr_q_post(1, 2, 16)   # v1 = Y
        asm.fsub_2d(2, 0, 30)      # v2 = d = X - c
        asm.fabs_2d(3, 2)          # v3 = |d|
        _emit_neon_kweight_pair(asm, kernel_id)

        # gh = wh * (ip00 + ip01 * d) -> v6
        asm.orr_v16b(6, 16, 16)
        asm.fmla_2d(6, 17, 2)
        asm.fmul_2d(6, 6, 4)

        # poly_c = iq02 + d * (iq12 + d * iq22) -> v7
        asm.orr_v16b(7, 20, 20)
        asm.fmla_2d(7, 21, 2)
        asm.fmul_2d(7, 7, 2)
        asm.fadd_2d(7, 7, 19)
        # gb = gh - gamma * wb * poly_c -> v8
        asm.fmul_2d(7, 7, 5)
        asm.orr_v16b(8, 6, 6)
        asm.fmls_2d(8, 18, 7)

        # eh = y - (bp0 + bp1 * d) -> v9
        asm.orr_v16b(9, 22, 22)
        asm.fmla_2d(9, 23, 2)
        asm.fsub_2d(9, 1, 9)

        # eb = y - (bq0 + d * (bq1 + d * bq2)) -> v10
        asm.orr_v16b(10, 25, 25)
        asm.fmla_2d(10, 26, 2)
        asm.fmul_2d(10, 10, 2)
        asm.fadd_2d(10, 10, 24)
        asm.fsub_2d(10, 1, 10)

        # Square residuals: r2h = eh^2 -> v9, r2b = eb^2 -> v10
        asm.fmul_2d(9, 9, 9)
        asm.fmul_2d(10, 10, 10)

        if do_lev:
            # Leverage hii_p = wh * (ip00 + d * (two_ip01 + d * ip11)) -> v0
            if two_ip01_reg is not None:
                asm.orr_v16b(0, two_ip01_reg, two_ip01_reg)
            else:
                asm.ldr_q(0, SP, W_TWO_IP01)
            asm.fmla_2d(0, 27, 2)
            asm.fmul_2d(0, 0, 2)
            asm.fadd_2d(0, 0, 16)
            asm.fmul_2d(0, 0, 4)       # hii_p
            asm.fsub_2d(0, 31, 0)      # 1 - hii_p
            if hfloor_reg is not None:
                hf = hfloor_reg
            else:
                asm.ldr_q_lit(3, "v_hfloor")
                hf = 3
            asm.fmax_2d(0, 0, hf)      # dp = max(1 - hii_p, 1e-8)

            # Leverage hii_q = wb * (a0 + d*(a1 + d*(a2 + d*(a3 + d*a4)))) -> v1
            asm.ldr_q(1, SP, W_A3)
            asm.ldr_q(7, SP, W_A4)
            asm.fmla_2d(1, 7, 2)
            asm.ldr_q(7, SP, W_A2)
            asm.fmla_2d(7, 1, 2)
            asm.ldr_q(1, SP, W_A1)
            asm.fmla_2d(1, 7, 2)
            asm.ldr_q(7, SP, W_A0)
            asm.fmla_2d(7, 1, 2)
            asm.fmul_2d(1, 7, 5)       # hii_q
            asm.fsub_2d(1, 31, 1)      # 1 - hii_q
            asm.fmax_2d(1, 1, hf)      # dq = max(1 - hii_q, 1e-8)

            if do_hc3:
                asm.fmul_2d(0, 0, 0)   # dp^2
                asm.fmul_2d(1, 1, 1)   # dq^2
            asm.fdiv_2d(9, 9, 0)       # r2h /= dp (or dp^2)
            asm.fdiv_2d(10, 10, 1)     # r2b /= dq (or dq^2)

        # V_cl += r2h * gh^2; V_rb += r2b * gb^2
        asm.fmul_2d(6, 6, 6)
        asm.fmul_2d(8, 8, 8)
        asm.fmla_2d(28, 9, 6)
        asm.fmla_2d(29, 10, 8)

        asm.subs_imm(3, 3, 1)
        asm.b_cond("ne", loop_lbl)
        asm.b("_p2_hc_reduce")

    # Hoisted VCE x Kernel dispatch (zero kernel or VCE branches inside inner HC loops)
    asm.cbnz(25, "_p2_vce_chk_hc3")
    # --- VCE = HC2 (0) ---
    asm.cbnz(24, "_p2_hc2_chk_epa")
    _emit_hc_kernel_loop("hc2_tri", 0, True, False)
    asm.label("_p2_hc2_chk_epa")
    asm.cmp_imm(24, 1)
    asm.b_cond("ne", "_p2_hc2_uni")
    _emit_hc_kernel_loop("hc2_epa", 1, True, False)
    asm.label("_p2_hc2_uni")
    _emit_hc_kernel_loop("hc2_uni", 2, True, False)

    # --- VCE = HC3 (1) ---
    asm.label("_p2_vce_chk_hc3")
    asm.cmp_imm(25, 1)
    asm.b_cond("ne", "_p2_vce_hc01")
    asm.cbnz(24, "_p2_hc3_chk_epa")
    _emit_hc_kernel_loop("hc3_tri", 0, True, True)
    asm.label("_p2_hc3_chk_epa")
    asm.cmp_imm(24, 1)
    asm.b_cond("ne", "_p2_hc3_uni")
    _emit_hc_kernel_loop("hc3_epa", 1, True, True)
    asm.label("_p2_hc3_uni")
    _emit_hc_kernel_loop("hc3_uni", 2, True, True)

    # --- VCE = HC0 (3) / HC1 (4) ---
    asm.label("_p2_vce_hc01")
    asm.cbnz(24, "_p2_hc01_chk_epa")
    _emit_hc_kernel_loop("hc01_tri", 0, False, False)
    asm.label("_p2_hc01_chk_epa")
    asm.cmp_imm(24, 1)
    asm.b_cond("ne", "_p2_hc01_uni")
    _emit_hc_kernel_loop("hc01_epa", 1, False, False)
    asm.label("_p2_hc01_uni")
    _emit_hc_kernel_loop("hc01_uni", 2, False, False)

    asm.label("_p2_hc_reduce")
    asm.faddp_d(28, 28)        # scalar V_cl
    asm.faddp_d(29, 29)        # scalar V_rb

    # Odd tail observation for HC0..HC3
    asm.tbz(27, 0, "_p2_hc_df")
    asm.sub_imm(4, 22, 1)
    asm.ldr_d_reg_lsl3(0, 19, 4)   # X[hi-1]
    asm.ldr_d_reg_lsl3(15, 20, 4)  # Y[hi-1]
    asm.ldr_d(8, SP, W_C)
    asm.fsub_d(6, 0, 8)            # d6 = d
    asm.fabs_d(7, 6)               # d7 = |d|
    asm.mov(0, 24)
    asm.fmov_d(0, 7)
    asm.ldr_d(1, SP, W_INVH)
    asm.bl("_kweight_scalar")
    asm.fmov_d(4, 0)               # d4 = wh
    asm.fmov_d(0, 7)
    asm.ldr_d(1, SP, W_INVB)
    asm.bl("_kweight_scalar")
    asm.fmov_d(5, 0)               # d5 = wb

    # gh = wh * (ip00 + ip01*d) -> d8
    asm.ldr_d(8, SP, W_IP00)
    asm.ldr_d(9, SP, W_IP01)
    asm.fmadd_d(8, 9, 6, 8)
    asm.fmul_d(8, 8, 4)

    # gb = gh - gamma * wb * (iq02 + d*(iq12 + d*iq22)) -> d9
    asm.ldr_d(9, SP, W_IQ12)
    asm.ldr_d(10, SP, W_IQ22)
    asm.fmadd_d(9, 10, 6, 9)
    asm.ldr_d(10, SP, W_IQ02)
    asm.fmadd_d(9, 9, 6, 10)
    asm.fmul_d(9, 9, 5)
    asm.ldr_d(10, SP, W_GAMMA)
    asm.fmsub_d(9, 10, 9, 8)

    # eh = y - (bp0 + bp1*d) -> d10, r2h = eh^2
    asm.ldr_d(10, SP, W_BP0)
    asm.ldr_d(11, SP, W_BP1)
    asm.fmadd_d(10, 11, 6, 10)
    asm.fsub_d(10, 15, 10)
    asm.fmul_d(10, 10, 10)

    # eb = y - (bq0 + d*(bq1 + d*bq2)) -> d11, r2b = eb^2
    asm.ldr_d(11, SP, W_BQ1)
    asm.ldr_d(12, SP, W_BQ2)
    asm.fmadd_d(11, 12, 6, 11)
    asm.ldr_d(12, SP, W_BQ0)
    asm.fmadd_d(11, 11, 6, 12)
    asm.fsub_d(11, 15, 11)
    asm.fmul_d(11, 11, 11)

    asm.cmp_imm(25, 1)
    asm.b_cond("hi", "_p2_tail_acc")
    # hii_p -> d0
    asm.ldr_d(0, SP, W_TWO_IP01)
    asm.ldr_d(1, SP, W_IP11)
    asm.fmadd_d(0, 1, 6, 0)
    asm.ldr_d(1, SP, W_IP00)
    asm.fmadd_d(0, 0, 6, 1)
    asm.fmul_d(0, 0, 4)
    asm.ldr_d_lit(2, "c_one")
    asm.fsub_d(0, 2, 0)
    asm.ldr_d_lit(3, "c_hfloor")
    asm.fmax_d(0, 0, 3)

    # hii_q -> d1
    asm.ldr_d(1, SP, W_A3)
    asm.ldr_d(12, SP, W_A4)
    asm.fmadd_d(1, 12, 6, 1)
    asm.ldr_d(12, SP, W_A2)
    asm.fmadd_d(1, 1, 6, 12)
    asm.ldr_d(12, SP, W_A1)
    asm.fmadd_d(1, 1, 6, 12)
    asm.ldr_d(12, SP, W_A0)
    asm.fmadd_d(1, 1, 6, 12)
    asm.fmul_d(1, 1, 5)
    asm.fsub_d(1, 2, 1)
    asm.fmax_d(1, 1, 3)

    asm.cbz(25, "_p2_tail_hc2")
    asm.fmul_d(0, 0, 0)
    asm.fmul_d(1, 1, 1)
    asm.label("_p2_tail_hc2")
    asm.fdiv_d(10, 10, 0)
    asm.fdiv_d(11, 11, 1)

    asm.label("_p2_tail_acc")
    asm.fmul_d(8, 8, 8)
    asm.fmul_d(9, 9, 9)
    asm.fmadd_d(28, 10, 8, 28)
    asm.fmadd_d(29, 11, 9, 29)

    asm.label("_p2_hc_df")
    # If HC1 (vce == 4): V_cl *= n_h / (n_h - 2); V_rb *= neff / (neff - 3)
    asm.cmp_imm(25, 4)
    asm.b_cond("ne", "_p2_store")
    asm.ldr(0, SP, W_NH)
    asm.sub_imm(1, 0, 2)
    asm.ucvtf_d_x(0, 0)
    asm.ucvtf_d_x(1, 1)
    asm.fdiv_d(0, 0, 1)
    asm.fmul_d(28, 28, 0)

    asm.sub_imm(1, 27, 3)
    asm.ucvtf_d_x(0, 27)
    asm.ucvtf_d_x(1, 1)
    asm.fdiv_d(0, 0, 1)
    asm.fmul_d(29, 29, 0)
    asm.b("_p2_store")

    # =========================================================================
    # NEAREST-NEIGHBOR VCE (vce == 2, CCT default, zero heap allocations)
    # =========================================================================
    asm.label("_p2_nn")
    asm.movi_2d_zero(28)           # V_cl
    asm.movi_2d_zero(29)           # V_rb
    asm.ldr_d_lit(16, "c_eps_sqrt")
    asm.ldr_d(17, SP, W_C)
    asm.ldr_d(18, SP, W_INVH)
    asm.ldr_d(19, SP, W_INVB)
    asm.ldr_d(20, SP, W_IP00)
    asm.ldr_d(21, SP, W_IP01)
    asm.ldr_d(22, SP, W_GAMMA)
    asm.ldr_d(23, SP, W_IQ02)
    asm.ldr_d(24, SP, W_IQ12)
    asm.ldr_d(25, SP, W_IQ22)
    asm.ldr_d_lit(26, "c_one")     # d26 = 1.0 (inlined scalar kernel constant)
    asm.movi_2d_zero(27)           # d27 = 0.0 (inlined scalar kernel + sum init)
    asm.ldr_d(30, SP, W_KS_H)      # d30 = kscale * inv_h (0.75*inv_h or 0.50*inv_h)
    asm.ldr_d(31, SP, W_KS_B)      # d31 = kscale * inv_b (0.75*inv_b or 0.50*inv_b)

    # x1 = xs = &X[lo], x2 = ys = &Y[lo], x3 = neff, x4 = cap = min(nnmatch, neff - 1)
    asm.add(1, 19, 21, shift_lsl=3)
    asm.add(2, 20, 21, shift_lsl=3)
    asm.mov(3, 27)
    asm.cbz(3, "_p2_store")
    asm.sub_imm(4, 3, 1)
    asm.cmp(26, 4)
    asm.csel(4, 26, 4, "lo")       # x4 = cap

    asm.movz(5, 0)                 # x5 = pos = 0
    asm.label("_nn_pos_loop")

    asm.ldr_d_reg_lsl3(8, 1, 5)    # d8 = xp = xs[pos]
    asm.mov(6, 5)                  # x6 = li = pos
    asm.label("_nn_tie_l")
    asm.cbz(6, "_nn_tie_r_init")
    asm.sub_imm(8, 6, 1)
    asm.ldr_d_reg_lsl3(9, 1, 8)
    asm.fcmp_d(9, 8)
    asm.b_cond("ne", "_nn_tie_r_init")
    asm.mov(6, 8)
    asm.b("_nn_tie_l")

    asm.label("_nn_tie_r_init")
    asm.mov(7, 5)                  # x7 = ri = pos
    asm.label("_nn_tie_r")
    asm.add_imm(8, 7, 1)
    asm.cmp(8, 3)
    asm.b_cond("hs", "_nn_expand")
    asm.ldr_d_reg_lsl3(9, 1, 8)
    asm.fcmp_d(9, 8)
    asm.b_cond("ne", "_nn_expand")
    asm.mov(7, 8)
    asm.b("_nn_tie_r")

    asm.label("_nn_expand")
    asm.sub(8, 7, 6)               # ri - li
    asm.cmp(8, 4)
    asm.b_cond("hs", "_nn_sum")

    # If li == 0 -> expand right
    asm.cbz(6, "_nn_adv_r")
    # If ri + 1 >= neff -> expand left
    asm.add_imm(8, 7, 1)
    asm.cmp(8, 3)
    asm.b_cond("hs", "_nn_adv_l")

    # Compare dleft = xp - xs[li-1] vs dright = xs[ri+1] - xp
    asm.sub_imm(9, 6, 1)
    asm.ldr_d_reg_lsl3(9, 1, 9)
    asm.fsub_d(9, 8, 9)            # d9 = dleft
    asm.ldr_d_reg_lsl3(10, 1, 8)
    asm.fsub_d(10, 10, 8)          # d10 = dright

    asm.fmax_d(11, 9, 10)
    asm.fmul_d(11, 11, 16)         # d11 = nn_tol = max(dleft, dright) * eps_sqrt

    asm.fsub_d(12, 9, 10)          # dleft - dright
    asm.fcmp_d(12, 11)
    asm.b_cond("gt", "_nn_adv_r")

    asm.fsub_d(12, 10, 9)          # dright - dleft
    asm.fcmp_d(12, 11)
    asm.b_cond("gt", "_nn_adv_l")

    # Tie within tol -> advance BOTH right and left!
    asm.add_imm(7, 7, 1)
    asm.ldr_d_reg_lsl3(9, 1, 7)
    asm.label("_nn_both_r")
    asm.add_imm(8, 7, 1)
    asm.cmp(8, 3)
    asm.b_cond("hs", "_nn_adv_l")
    asm.ldr_d_reg_lsl3(10, 1, 8)
    asm.fcmp_d(10, 9)
    asm.b_cond("ne", "_nn_adv_l")
    asm.mov(7, 8)
    asm.b("_nn_both_r")

    asm.label("_nn_adv_r")
    asm.add_imm(7, 7, 1)
    asm.ldr_d_reg_lsl3(9, 1, 7)
    asm.label("_nn_adv_r_tie")
    asm.add_imm(8, 7, 1)
    asm.cmp(8, 3)
    asm.b_cond("hs", "_nn_expand")
    asm.ldr_d_reg_lsl3(10, 1, 8)
    asm.fcmp_d(10, 9)
    asm.b_cond("ne", "_nn_expand")
    asm.mov(7, 8)
    asm.b("_nn_adv_r_tie")

    asm.label("_nn_adv_l")
    asm.sub_imm(6, 6, 1)
    asm.ldr_d_reg_lsl3(9, 1, 6)
    asm.label("_nn_adv_l_tie")
    asm.cbz(6, "_nn_expand")
    asm.sub_imm(8, 6, 1)
    asm.ldr_d_reg_lsl3(10, 1, 8)
    asm.fcmp_d(10, 9)
    asm.b_cond("ne", "_nn_expand")
    asm.mov(6, 8)
    asm.b("_nn_adv_l_tie")

    # Compute Ji = ri - li, sy = sum(ys[li..ri]) - ys[pos]
    asm.label("_nn_sum")
    asm.sub(8, 7, 6)               # x8 = Ji
    asm.cbz(8, "_ss_degenerate")
    asm.fmov_d(9, 27)              # d9 = sy = 0.0 (zero rodata load)
    asm.mov(9, 6)                  # x9 = j = li
    asm.label("_nn_sum_loop")
    asm.ldr_d_reg_lsl3(10, 2, 9)
    asm.fadd_d(9, 9, 10)
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 7)
    asm.b_cond("ls", "_nn_sum_loop")

    asm.ldr_d_reg_lsl3(10, 2, 5)   # d10 = ys[pos]
    asm.fsub_d(9, 9, 10)           # sy -= ys[pos]
    asm.ucvtf_d_x(11, 8)           # d11 = (double)Ji
    asm.fdiv_d(9, 9, 11)           # sy / Ji
    asm.fsub_d(9, 10, 9)           # diff = ys[pos] - sy / Ji
    asm.fmul_d(9, 9, 9)            # diff^2
    asm.add_imm(9, 8, 1)           # Ji + 1
    asm.ucvtf_d_x(12, 9)
    asm.fdiv_d(11, 11, 12)         # Ji / (Ji + 1)
    asm.fmul_d(13, 11, 9)          # d13 = r2

    # Inlined scalar kernel weights wh (d14), wb (d15) for d = xp - c (matches C static inline)
    asm.fsub_d(12, 8, 17)          # d12 = d = xp - c
    asm.fabs_d(11, 12)             # d11 = |d|
    asm.cbnz(24, "_nn_kw_chk_epa")
    # Triangular: max(1 - |d|*inv_h, 0) * inv_h
    asm.fmsub_d(14, 11, 18, 26)
    asm.fmax_d(14, 14, 27)
    asm.fmul_d(14, 14, 18)
    asm.fmsub_d(15, 11, 19, 26)
    asm.fmax_d(15, 15, 27)
    asm.fmul_d(15, 15, 19)
    asm.b("_nn_kw_done")

    asm.label("_nn_kw_chk_epa")
    asm.cmp_imm(24, 1)
    asm.b_cond("ne", "_nn_kw_uni")
    # Epanechnikov: max(1 - u^2, 0) * (0.75 * inv_h)
    asm.fmul_d(14, 11, 18)
    asm.fmsub_d(14, 14, 14, 26)
    asm.fmax_d(14, 14, 27)
    asm.fmul_d(14, 14, 30)
    asm.fmul_d(15, 11, 19)
    asm.fmsub_d(15, 15, 15, 26)
    asm.fmax_d(15, 15, 27)
    asm.fmul_d(15, 15, 31)
    asm.b("_nn_kw_done")

    asm.label("_nn_kw_uni")
    # Uniform: (u <= 1.0) ? (0.5 * inv_h) : 0.0
    asm.fmul_d(14, 11, 18)
    asm.fcmp_d(14, 26)
    asm.fcsel_d(14, 30, 27, "ls")
    asm.fmul_d(15, 11, 19)
    asm.fcmp_d(15, 26)
    asm.fcsel_d(15, 31, 27, "ls")

    asm.label("_nn_kw_done")
    # gh = wh * (ip00 + ip01 * d) -> d0
    asm.fmadd_d(0, 21, 12, 20)
    asm.fmul_d(0, 0, 14)

    # gb = gh - gamma * wb * (iq02 + d*(iq12 + d*iq22)) -> d1
    asm.fmadd_d(1, 25, 12, 24)
    asm.fmadd_d(1, 1, 12, 23)
    asm.fmul_d(1, 1, 15)
    asm.fmsub_d(1, 22, 1, 0)

    asm.fmul_d(0, 0, 0)            # gh^2
    asm.fmul_d(1, 1, 1)            # gb^2
    asm.fmadd_d(28, 13, 0, 28)
    asm.fmadd_d(29, 13, 1, 29)

    asm.add_imm(5, 5, 1)
    asm.cmp(5, 3)
    asm.b_cond("lo", "_nn_pos_loop")
    asm.b("_p2_store")

    # =========================================================================
    # DEGENERATE / SINGULAR HANDLER & EPILOGUE
    # =========================================================================
    asm.label("_ss_degenerate")
    asm.ldr_d_lit(0, "c_nan")
    asm.str_d(0, 23, 0)            # out->mu_cl = NaN
    asm.str_d(0, 23, 8)            # out->mu_bc = NaN
    asm.str_d(0, 23, 16)           # out->v_cl  = NaN
    asm.str_d(0, 23, 24)           # out->v_rb  = NaN
    asm.ldr(0, SP, W_NH)
    asm.str(0, 23, 32)             # out->n_h
    asm.b("_ss_epilogue")

    asm.label("_p2_store")
    asm.str_d(28, 23, 16)          # out->v_cl
    asm.str_d(29, 23, 24)          # out->v_rb

    asm.label("_ss_epilogue")
    asm.ldp_d(8, 9, SP, 336)
    asm.ldp_d(10, 11, SP, 352)
    asm.ldp_d(12, 13, SP, 368)
    asm.ldp_d(14, 15, SP, 384)
    asm.ldp(27, 28, SP, 416)
    asm.ldp(25, 26, SP, 432)
    asm.ldp(23, 24, SP, 448)
    asm.ldp(21, 22, SP, 464)
    asm.ldp(19, 20, SP, 480)
    asm.ldp(FP, LR, SP, 496)
    asm.add_imm(SP, SP, 512)
    asm.ret()


def emit_eval_query_subroutine(asm: Arm64Asm) -> None:
    """Emit `_eval_query`: evaluate one Sharp RD specification (both sides + combine).

    Inputs:
      x0 = X_ptr, x1 = Y_ptr, x2 = n_obs, x3 = query_ptr, x4 = result_ptr
    Stack frame (192 bytes):
      SP + 16  .. 55  : SideOut_L (5 x 8B)
      SP + 64  .. 103 : SideOut_R (5 x 8B)
      SP + 112 .. 191 : saved x19..x26, FP, LR
    """
    asm.label("_eval_query")
    asm.sub_imm(SP, SP, 192)
    asm.stp(FP, LR, SP, 176)
    asm.stp(19, 20, SP, 160)
    asm.stp(21, 22, SP, 144)
    asm.stp(23, 24, SP, 128)
    asm.stp(25, 26, SP, 112)

    asm.mov(19, 0)  # X_ptr
    asm.mov(20, 1)  # Y_ptr
    asm.mov(21, 2)  # n_obs
    asm.mov(22, 3)  # query_ptr
    asm.mov(23, 4)  # result_ptr

    # cut_idx = lower_bound(X, 0, n_obs, c)
    asm.ldr_d(0, 22, 0)  # c
    asm.mov(0, 19)
    asm.movz(1, 0)
    asm.mov(2, 21)
    asm.bl("_lower_bound_f64")
    asm.mov(24, 0)       # x24 = cut_idx

    # Left side: lo_l = lower_bound(X, 0, cut_idx, c - max(h_l, b_l))
    asm.ldr_d(0, 22, 0)  # c
    asm.ldr_d(1, 22, 8)  # h_l
    asm.ldr_d(2, 22, 24) # b_l
    asm.fmax_d(1, 1, 2)
    asm.fsub_d(0, 0, 1)  # c - dmax_l
    asm.mov(0, 19)
    asm.movz(1, 0)
    asm.mov(2, 24)
    asm.bl("_lower_bound_f64")
    asm.mov(2, 0)        # lo_l
    asm.mov(0, 19)
    asm.mov(1, 20)
    asm.mov(3, 24)       # hi_l = cut_idx
    asm.mov(4, 22)       # query_ptr
    asm.movz(5, 0)       # side = 0 (left)
    asm.add_imm(6, SP, 16)  # &SideOut_L
    asm.bl("_solve_side")

    # Right side: hi_r = upper_bound(X, cut_idx, n_obs, c + max(h_r, b_r))
    asm.ldr_d(0, 22, 0)  # c
    asm.ldr_d(1, 22, 16) # h_r
    asm.ldr_d(2, 22, 32) # b_r
    asm.fmax_d(1, 1, 2)
    asm.fadd_d(0, 0, 1)  # c + dmax_r
    asm.mov(0, 19)
    asm.mov(1, 24)
    asm.mov(2, 21)
    asm.bl("_upper_bound_f64")
    asm.mov(3, 0)        # hi_r
    asm.mov(0, 19)
    asm.mov(1, 20)
    asm.mov(2, 24)       # lo_r = cut_idx
    asm.mov(4, 22)
    asm.movz(5, 1)       # side = 1 (right)
    asm.add_imm(6, SP, 64)  # &SideOut_R
    asm.bl("_solve_side")

    # Combine left & right
    asm.ldr_d(0, SP, 16)   # sl.mu_cl
    asm.ldr_d(1, SP, 64)   # sr.mu_cl
    asm.fsub_d(0, 1, 0)    # d0 = tau_conv

    asm.ldr_d(2, SP, 24)   # sl.mu_bc
    asm.ldr_d(3, SP, 72)   # sr.mu_bc
    asm.fsub_d(1, 3, 2)    # d1 = tau_bc

    asm.ldr_d(2, SP, 32)   # sl.v_cl
    asm.ldr_d(3, SP, 80)   # sr.v_cl
    asm.fadd_d(2, 2, 3)
    asm.fsqrt_d(2, 2)      # d2 = se_conv

    asm.ldr_d(3, SP, 40)   # sl.v_rb
    asm.ldr_d(4, SP, 88)   # sr.v_rb
    asm.fadd_d(3, 3, 4)
    asm.fsqrt_d(3, 3)      # d3 = se_rb

    asm.fdiv_d(4, 0, 2)    # d4 = z_conv
    asm.fdiv_d(5, 1, 3)    # d5 = z_rb

    asm.ldr(0, SP, 48)     # sl.n_h
    asm.ldr(1, SP, 96)     # sr.n_h
    asm.ucvtf_d_x(6, 0)    # d6 = n_eff_l
    asm.ucvtf_d_x(7, 1)    # d7 = n_eff_r

    asm.str_d(0, 23, 0)
    asm.str_d(1, 23, 8)
    asm.str_d(2, 23, 16)
    asm.str_d(3, 23, 24)
    asm.str_d(4, 23, 32)
    asm.str_d(5, 23, 40)
    asm.str_d(6, 23, 48)
    asm.str_d(7, 23, 56)

    asm.ldp(25, 26, SP, 112)
    asm.ldp(23, 24, SP, 128)
    asm.ldp(21, 22, SP, 144)
    asm.ldp(19, 20, SP, 160)
    asm.ldp(FP, LR, SP, 176)
    asm.add_imm(SP, SP, 192)
    asm.ret()


def build_rdrobust_binary(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()

    # Read-only FP64 & NEON constants
    asm.add_f64_const("c_zero", 0.0)
    asm.add_f64_const("c_one", 1.0)
    asm.add_f64_const("c_075", 0.75)
    asm.add_f64_const("c_050", 0.5)
    asm.add_f64_const("c_hfloor", 1e-8)
    asm.add_f64_const("c_eps_sqrt", 1.4901161193847656e-8)
    asm.add_f64_const("c_det_eps", 1e-18)
    asm.add_f64_const("c_rel_eps", 1e-14)
    asm.add_f64_const("c_nan", float("nan"))
    asm.add_f64x2_const("v_one", 1.0, 1.0)
    asm.add_f64x2_const("v_hfloor", 1e-8, 1e-8)

    # =========================================================================
    # ENTRY POINT `_main` (macOS LC_MAIN: x0=argc, x1=argv)
    # =========================================================================
    asm.label("_main")
    asm.sub_imm(SP, SP, 128)

    # Require argc >= 3
    asm.cmp_imm(0, 3)
    asm.b_cond("ge", "_argc_ok")
    emit_write_literal(asm, "s_usage", b"Usage: rdrobust_arm64 <input.bin> <output.bin>\n")
    emit_exit(asm, 1)

    asm.label("_argc_ok")
    asm.ldr(19, 1, 8)   # x19 = argv[1] (input.bin)
    asm.ldr(20, 1, 16)  # x20 = argv[2] (output.bin)

    # Open + mmap input file read-only (returns x0 = in_map, x1 = file_size)
    asm.mov(0, 19)
    asm.movz(1, 64)
    asm.bl("_open_mmap_ro")
    asm.mov(21, 0)      # x21 = in_map
    asm.mov(12, 1)      # x12 = file_size

    # Check input magic == MAGIC_IN
    asm.ldr(0, 21, 0)
    asm.mov_imm64(1, MAGIC_IN)
    asm.cmp(0, 1)
    asm.b_cond("eq", "_magic_ok")
    emit_exit(asm, 6)

    asm.label("_magic_ok")
    asm.ldr(23, 21, 8)   # x23 = n_obs
    asm.ldr(24, 21, 16)  # x24 = n_queries
    asm.ldr(25, 21, 24)  # x25 = repeats
    asm.cbnz(25, "_rep_ok")
    asm.movz(25, 1)
    asm.label("_rep_ok")
    asm.ldr(9, 21, 32)   # x9  = x_offset
    asm.ldr(10, 21, 40)  # x10 = y_offset
    asm.ldr(11, 21, 48)  # x11 = q_offset

    # Strict overflow-safe header & file bounds validation (exit 8 on invalid header)
    # 1. n_obs <= file_size >> 3; x_offset, y_offset in [64, file_size - n_obs*8]
    asm.lsr_imm(0, 12, 3)
    asm.cmp(23, 0)
    asm.b_cond("hi", "_bad_header")
    asm.lsl_imm(0, 23, 3)       # obs_bytes (cannot overflow)
    asm.sub(1, 12, 0)           # max_xy_off = file_size - obs_bytes
    asm.cmp_imm(9, 64)
    asm.b_cond("lo", "_bad_header")
    asm.cmp(9, 1)
    asm.b_cond("hi", "_bad_header")
    asm.cmp_imm(10, 64)
    asm.b_cond("lo", "_bad_header")
    asm.cmp(10, 1)
    asm.b_cond("hi", "_bad_header")

    # 2. n_queries <= file_size >> 6 (also guarantees (n_queries+1)*64 cannot overflow)
    asm.lsr_imm(0, 12, 6)
    asm.cmp(24, 0)
    asm.b_cond("hi", "_bad_header")
    asm.mov_imm64(2, 1 << 26)   # cap at 67M queries (~4 GiB output)
    asm.cmp(24, 2)
    asm.b_cond("hi", "_bad_header")
    asm.lsl_imm(0, 24, 6)       # q_bytes (cannot overflow)
    asm.sub(1, 12, 0)           # max_q_off = file_size - q_bytes
    asm.cmp_imm(11, 64)
    asm.b_cond("lo", "_bad_header")
    asm.cmp(11, 1)
    asm.b_cond("hi", "_bad_header")
    asm.b("_header_ok")

    asm.label("_bad_header")
    emit_exit(asm, 8)

    asm.label("_header_ok")
    asm.add(26, 21, 9)   # x26 = X_ptr
    asm.add(27, 21, 10)  # x27 = Y_ptr
    asm.add(28, 21, 11)  # x28 = Q_ptr

    # Pre-validate query enum codes (kernel in {0,1,2}, vce in {0..4}, nnmatch>=1 if vce==2)
    asm.movz(5, 0)
    asm.label("_val_q_loop")
    asm.cmp(5, 24)
    asm.b_cond("hs", "_val_q_done")
    asm.lsl_imm(6, 5, 6)
    asm.add(6, 28, 6)    # &Q[i]
    asm.ldr(0, 6, 40)    # kernel
    asm.cmp_imm(0, 2)
    asm.b_cond("hi", "_bad_query")
    asm.ldr(1, 6, 48)    # vce
    asm.cmp_imm(1, 4)
    asm.b_cond("hi", "_bad_query")
    asm.cmp_imm(1, 2)
    asm.b_cond("ne", "_val_q_next")
    asm.ldr(2, 6, 56)    # nnmatch
    asm.cbz(2, "_bad_query")
    asm.label("_val_q_next")
    asm.add_imm(5, 5, 1)
    asm.b("_val_q_loop")

    asm.label("_bad_query")
    emit_exit(asm, 9)

    asm.label("_val_q_done")

    # Allocate output buffer via SYS_mmap: out_bytes = (n_queries + 1) * 64
    asm.add_imm(1, 24, 1)
    asm.lsl_imm(1, 1, 6)
    asm.str(1, SP, 8)    # [SP+8] = out_bytes
    emit_mmap_anon(asm, 1, 22)  # x22 = out_buf
    asm.str(22, SP, 0)

    # Read monotonic hardware timer frequency & start ticks
    asm.mrs_cntfrq(0)
    asm.str(0, SP, 16)   # [SP+16] = cntfrq_hz
    asm.isb()
    asm.mrs_cntvct(0)
    asm.str(0, SP, 24)   # [SP+24] = t0

    # --- Compute loop: repeats x n_queries ---
    asm.mov(0, 25)
    asm.str(0, SP, 32)   # [SP+32] = rem_repeats
    asm.label("_rep_loop")
    asm.movz(0, 0)
    asm.str(0, SP, 40)   # [SP+40] = q_idx
    asm.label("_q_loop")
    asm.ldr(5, SP, 40)
    asm.cmp(5, 24)
    asm.b_cond("hs", "_q_done")

    asm.mov(0, 26)       # X_ptr
    asm.mov(1, 27)       # Y_ptr
    asm.mov(2, 23)       # n_obs
    asm.lsl_imm(6, 5, 6) # q_idx * 64
    asm.add(3, 28, 6)    # &Q[q_idx]
    asm.add_imm(4, 22, 64)
    asm.add(4, 4, 6)     # &results[q_idx]
    asm.bl("_eval_query")

    asm.ldr(5, SP, 40)
    asm.add_imm(5, 5, 1)
    asm.str(5, SP, 40)
    asm.b("_q_loop")

    asm.label("_q_done")
    asm.ldr(0, SP, 32)
    asm.subs_imm(0, 0, 1)
    asm.str(0, SP, 32)
    asm.b_cond("ne", "_rep_loop")

    # End monotonic hardware timer
    asm.isb()
    asm.mrs_cntvct(1)
    asm.ldr(0, SP, 24)
    asm.sub(1, 1, 0)     # x1 = compute_ticks
    asm.str(1, SP, 48)   # [SP+48] = compute_ticks

    # Fill 64-byte OutHeader
    asm.mov_imm64(0, MAGIC_OUT)
    asm.str(0, 22, 0)
    asm.str(24, 22, 8)   # n_queries
    asm.str(1, 22, 16)   # compute_ticks
    asm.ldr(2, SP, 16)
    asm.str(2, 22, 24)   # cntfrq_hz
    asm.str(23, 22, 32)  # n_obs
    asm.str(25, 22, 40)  # repeats
    asm.movz(0, 0)
    asm.str(0, 22, 48)
    asm.str(0, 22, 56)

    # Write output.bin
    asm.mov(0, 20)
    asm.mov(1, 22)
    asm.ldr(2, SP, 8)
    asm.bl("_write_file")

    # Print query 0 high-precision results (only if n_queries > 0!) + timing to stdout (zero libc)
    asm.cbz(24, "_print_summary_only")
    q0_fields = [
        ("s_tau_conv", b"tau_conv=", 64),
        ("s_tau_bc",   b"\ntau_bc=", 72),
        ("s_se_conv",  b"\nse_conv=", 80),
        ("s_se_rb",    b"\nse_rb=", 88),
        ("s_z_conv",   b"\nz_conv=", 96),
        ("s_z_rb",     b"\nz_rb=", 104),
    ]
    for lbl, text, off in q0_fields:
        emit_write_literal(asm, lbl, text)
        asm.ldr_d(0, 22, off)
        asm.bl("_print_f64_15")

    emit_write_literal(asm, "s_neffl", b"\nn_eff_l=")
    asm.ldr_d(0, 22, 112)
    asm.fcvtzs_x_d(0, 0)
    asm.bl("_print_u64")

    emit_write_literal(asm, "s_neffr", b"\nn_eff_r=")
    asm.ldr_d(0, 22, 120)
    asm.fcvtzs_x_d(0, 0)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_nl_q0", b"\n")

    asm.label("_print_summary_only")
    emit_write_literal(asm, "s_nq", b"n_queries=")
    asm.mov(0, 24)
    asm.bl("_print_u64")

    emit_write_literal(asm, "s_ticks", b"\ncompute_ticks=")
    asm.ldr(0, SP, 48)
    asm.bl("_print_u64")

    emit_write_literal(asm, "s_freq", b"\ncntfrq_hz=")
    asm.ldr(0, SP, 16)
    asm.bl("_print_u64")

    # Overflow-safe compute_ns = (ticks / freq)*1e9 + ((ticks % freq)*1e9)/freq
    emit_write_literal(asm, "s_ns", b"\ncompute_ns=")
    asm.ldr(1, SP, 48)   # ticks
    asm.ldr(2, SP, 16)   # freq
    asm.udiv(3, 1, 2)    # sec = ticks / freq
    asm.msub(4, 3, 2, 1) # rem = ticks % freq
    asm.mov_imm64(5, 1_000_000_000)
    asm.mul(3, 3, 5)     # sec * 1e9
    asm.mul(4, 4, 5)     # rem * 1e9 (rem < freq <= 1e9, so < 1e18 < 2^64)
    asm.udiv(4, 4, 2)    # (rem * 1e9) / freq
    asm.add(0, 3, 4)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_nl_end", b"\n")

    emit_exit(asm, 0)

    # =========================================================================
    # SUBROUTINES
    # =========================================================================
    emit_eval_query_subroutine(asm)
    emit_solve_side_subroutine(asm)
    emit_binary_search_subroutines(asm)
    emit_kweight_scalar_subroutine(asm)
    emit_open_lseek_mmap_ro_subroutine(asm)
    emit_write_file_subroutine(asm)
    emit_print_f64_15_subroutine(asm)
    emit_print_u64_subroutine(asm)

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(
        machine_bytes,
        code_len,
        out_path,
        identifier="rdrobust_arm64",
    )


def main() -> None:
    out_path = REPO_ROOT / "dist" / "rdrobust_arm64"
    meta = build_rdrobust_binary(out_path)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
