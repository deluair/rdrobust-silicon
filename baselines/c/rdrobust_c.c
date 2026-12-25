/*
 * Matched-Algorithm C Baseline for rdrobust-silicon
 *
 * Implements the exact Calonico-Cattaneo-Titiunik (2014) local linear (p=1)
 * and local quadratic bias-corrected (q=2) Sharp RD estimator with:
 *   - Triangular, Epanechnikov, and Uniform kernels (hoisted loops in Pass 1 & HC Pass 2)
 *   - Strict scalar reductions (default IEEE-754 clang -O3; see rdrobust_c_simd.c for 2-lane SIMD)
 *   - HC0, HC1, HC2, HC3, and Nearest-Neighbor (nnmatch) robust variance
 *   - O(log N) binary-search window & effective sample count (no per-obs branch in Pass 1)
 *   - Identical binary input/output protocol (`RDRBIN01` / `RDRBOUT1`)
 *   - Identical monotonic hardware timer (`cntvct_el0` / `cntfrq_el0`)
 *
 * Compiled with: clang -O3 -mcpu=native -o build/rdrobust_c baselines/c/rdrobust_c.c -lm
 */

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAGIC_IN  0x52445242494E3031ULL
#define MAGIC_OUT 0x524452424F555431ULL

typedef struct {
    uint64_t magic;
    uint64_t n_obs;
    uint64_t n_queries;
    uint64_t repeats;
    uint64_t x_offset;
    uint64_t y_offset;
    uint64_t q_offset;
    uint64_t reserved;
} InHeader;

typedef struct {
    double c;
    double h_l;
    double h_r;
    double b_l;
    double b_r;
    uint64_t kernel;   /* 0=tri, 1=epa, 2=uni */
    uint64_t vce;      /* 0=hc2, 1=hc3, 2=nn, 3=hc0, 4=hc1 */
    uint64_t nnmatch;  /* default 3 */
} RdQuery;

typedef struct {
    uint64_t magic;
    uint64_t n_queries;
    uint64_t compute_ticks;
    uint64_t cntfrq_hz;
    uint64_t n_obs;
    uint64_t repeats;
    uint64_t reserved0;
    uint64_t reserved1;
} OutHeader;

typedef struct {
    double tau_conv;
    double tau_bc;
    double se_conv;
    double se_rb;
    double z_conv;
    double z_rb;
    double n_eff_l;
    double n_eff_r;
} RdResult;

static inline uint64_t read_cntvct(void) {
    uint64_t val;
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0" : "=r"(val));
    return val;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t val;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(val));
    return val;
}

static inline double kweight_tri(double ad, double inv_h) {
    double t = 1.0 - ad * inv_h;
    return (t > 0.0) ? (t * inv_h) : 0.0;
}

static inline double kweight_epa(double ad, double inv_h) {
    double u = ad * inv_h;
    double t = 1.0 - u * u;
    return (t > 0.0) ? (0.75 * t * inv_h) : 0.0;
}

static inline double kweight_uni(double ad, double inv_h) {
    return (ad * inv_h <= 1.0) ? (0.5 * inv_h) : 0.0;
}

static inline double kweight_any(double ad, double inv_h, uint64_t kernel) {
    if (kernel == 0) return kweight_tri(ad, inv_h);
    if (kernel == 1) return kweight_epa(ad, inv_h);
    return kweight_uni(ad, inv_h);
}

static inline uint64_t lower_bound_f64(const double *X, uint64_t lo, uint64_t hi, double val) {
    while (lo < hi) {
        uint64_t mid = lo + ((hi - lo) >> 1);
        if (X[mid] < val) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static inline uint64_t upper_bound_f64(const double *X, uint64_t lo, uint64_t hi, double val) {
    while (lo < hi) {
        uint64_t mid = lo + ((hi - lo) >> 1);
        if (X[mid] <= val) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

typedef struct {
    double mu_cl;
    double mu_bc;
    double v_cl;
    double v_rb;
    uint64_t n_h;
} SideOut;

#define PASS1_BODY(KW_FN)                                                 \
    for (uint64_t i = lo; i < hi; i++) {                                  \
        double d = X[i] - c;                                              \
        double ad = fabs(d);                                              \
        double y = Y[i];                                                  \
        double wh = KW_FN(ad, inv_h);                                     \
        double wb = KW_FN(ad, inv_b);                                     \
        double d2 = d * d;                                                \
        double wh_d = wh * d;                                             \
        double wh_d2 = wh * d2;                                           \
        sh0 += wh; sh1 += wh_d; sh2 += wh_d2; sh3 += wh_d2 * d;           \
        th0 += wh * y; th1 += wh_d * y;                                   \
        double wb_d = wb * d;                                             \
        double wb_d2 = wb * d2;                                           \
        sb0 += wb; sb1 += wb_d; sb2 += wb_d2; sb3 += wb_d2 * d;           \
        sb4 += wb_d2 * d2;                                                \
        tb0 += wb * y; tb1 += wb_d * y; tb2 += wb_d2 * y;                 \
    }

#define PASS2_HC_BODY(KW_FN, DO_LEV, DO_HC3)                              \
    for (uint64_t i = lo; i < hi; i++) {                                  \
        double d = X[i] - c;                                              \
        double ad = fabs(d);                                              \
        double y = Y[i];                                                  \
        double wh = KW_FN(ad, inv_h);                                     \
        double wb = KW_FN(ad, inv_b);                                     \
        double gh = wh * (ip00 + ip01 * d);                               \
        double gb = gh - gamma * wb * (iq02 + d * (iq12 + d * iq22));     \
        double eh = y - (bp0 + bp1 * d);                                  \
        double eb = y - (bq0 + d * (bq1 + d * bq2));                      \
        double r2h = eh * eh;                                             \
        double r2b = eb * eb;                                             \
        if (DO_LEV) {                                                     \
            double hii_p = wh * (ip00 + d * (two_ip01 + d * ip11));       \
            double hii_q = wb * (a0 + d * (a1 + d * (a2 + d * (a3 + d * a4)))); \
            double dp = 1.0 - hii_p; if (dp < hfloor) dp = hfloor;        \
            double dq = 1.0 - hii_q; if (dq < hfloor) dq = hfloor;        \
            if (DO_HC3) { dp *= dp; dq *= dq; }                           \
            r2h /= dp; r2b /= dq;                                         \
        }                                                                 \
        v_cl += r2h * gh * gh;                                            \
        v_rb += r2b * gb * gb;                                            \
    }

#define PASS2_NN_BODY(KW_FN)                                              \
    do {                                                                  \
        for (uint64_t pos = 0; pos < neff; pos++) {                       \
            double xp = xs[pos];                                          \
            uint64_t li = pos;                                            \
            while (li > 0 && xs[li - 1] == xp) li--;                      \
            uint64_t ri = pos;                                            \
            while (ri + 1 < neff && xs[ri + 1] == xp) ri++;               \
            while ((ri - li) < cap) {                                     \
                if (li == 0) {                                            \
                    double vr = xs[ri + 1];                               \
                    ri++;                                                 \
                    while (ri + 1 < neff && xs[ri + 1] == vr) ri++;       \
                } else if (ri + 1 >= neff) {                              \
                    double vl = xs[li - 1];                               \
                    li--;                                                 \
                    while (li > 0 && xs[li - 1] == vl) li--;              \
                } else {                                                  \
                    double dleft = xp - xs[li - 1];                       \
                    double dright = xs[ri + 1] - xp;                      \
                    double nn_tol = ((dleft > dright) ? dleft : dright) * eps_sqrt; \
                    if (dleft - dright > nn_tol) {                        \
                        double vr = xs[ri + 1];                           \
                        ri++;                                             \
                        while (ri + 1 < neff && xs[ri + 1] == vr) ri++;   \
                    } else if (dright - dleft > nn_tol) {                 \
                        double vl = xs[li - 1];                           \
                        li--;                                             \
                        while (li > 0 && xs[li - 1] == vl) li--;          \
                    } else {                                              \
                        double vr = xs[ri + 1];                           \
                        ri++;                                             \
                        while (ri + 1 < neff && xs[ri + 1] == vr) ri++;   \
                        double vl = xs[li - 1];                           \
                        li--;                                             \
                        while (li > 0 && xs[li - 1] == vl) li--;          \
                    }                                                     \
                }                                                         \
            }                                                             \
            uint64_t ji = ri - li;                                        \
            double sy = 0.0;                                              \
            for (uint64_t j = li; j <= ri; j++) sy += ys[j];              \
            sy -= ys[pos];                                                \
            double diff = ys[pos] - sy / (double)ji;                      \
            double r2 = ((double)ji / (double)(ji + 1)) * diff * diff;    \
            double d = xp - c;                                            \
            double ad = fabs(d);                                          \
            double wh = KW_FN(ad, inv_h);                                 \
            double wb = KW_FN(ad, inv_b);                                 \
            double gh = wh * (ip00 + ip01 * d);                           \
            double gb = gh - gamma * wb * (iq02 + d * (iq12 + d * iq22)); \
            v_cl += r2 * gh * gh;                                         \
            v_rb += r2 * gb * gb;                                         \
        }                                                                 \
    } while (0)

static inline __attribute__((always_inline)) uint64_t count_within_bw(
    const double *X,
    uint64_t lo,
    uint64_t hi,
    double c,
    double bw,
    double inv_bw,
    uint64_t kernel,
    int side
) {
    if (side == 0) {
        uint64_t idx = lower_bound_f64(X, lo, hi, c - bw);
        while (idx > lo && kweight_any(fabs(X[idx - 1] - c), inv_bw, kernel) > 0.0) idx--;
        while (idx < hi && kweight_any(fabs(X[idx] - c), inv_bw, kernel) <= 0.0) idx++;
        return hi - idx;
    } else {
        uint64_t idx = upper_bound_f64(X, lo, hi, c + bw);
        while (idx < hi && kweight_any(fabs(X[idx] - c), inv_bw, kernel) > 0.0) idx++;
        while (idx > lo && kweight_any(fabs(X[idx - 1] - c), inv_bw, kernel) <= 0.0) idx--;
        return idx - lo;
    }
}

static inline SideOut degenerate_side(uint64_t n_h) {
    SideOut out = {NAN, NAN, NAN, NAN, n_h};
    return out;
}

static SideOut solve_side(
    const double * __restrict X,
    const double * __restrict Y,
    uint64_t lo,
    uint64_t hi,
    double c,
    double h,
    double b,
    uint64_t kernel,
    uint64_t vce,
    uint64_t nnmatch,
    int side
) {
    if (!isfinite(c) || !isfinite(h) || !isfinite(b) || !(h > 0.0) || !(b > 0.0)) {
        return degenerate_side(0);
    }

    const double inv_h = 1.0 / h;
    const double inv_b = 1.0 / b;
    const double dmax = (b >= h) ? b : h;
    const double inv_dmax = 1.0 / dmax;

    while (lo < hi && kweight_any(fabs(X[lo] - c), inv_dmax, kernel) <= 0.0) lo++;
    while (hi > lo && kweight_any(fabs(X[hi - 1] - c), inv_dmax, kernel) <= 0.0) hi--;

    const uint64_t neff = hi - lo;

    /* O(log N) exact n_h and n_b counts */
    const uint64_t n_h = count_within_bw(X, lo, hi, c, h, inv_h, kernel, side);
    const uint64_t n_b = (b >= h) ? neff : count_within_bw(X, lo, hi, c, b, inv_b, kernel, side);

    if (n_h < 2 || n_b < 3) {
        return degenerate_side(n_h);
    }
    if (vce == 4 && (n_h <= 2 || neff <= 3)) {
        return degenerate_side(n_h);
    }

    /* Pass 1: 14-moment accumulation (hoisted by kernel) */
    double sh0 = 0.0, sh1 = 0.0, sh2 = 0.0, sh3 = 0.0, th0 = 0.0, th1 = 0.0;
    double sb0 = 0.0, sb1 = 0.0, sb2 = 0.0, sb3 = 0.0, sb4 = 0.0, tb0 = 0.0, tb1 = 0.0, tb2 = 0.0;

    if (kernel == 0) { PASS1_BODY(kweight_tri); }
    else if (kernel == 1) { PASS1_BODY(kweight_epa); }
    else { PASS1_BODY(kweight_uni); }

    /* 2x2 symmetric inverse of G_p with singularity/conditioning guard */
    double sh0_sh2 = sh0 * sh2;
    double detp = sh0_sh2 - sh1 * sh1;
    if (!(sh0 > 1e-18) || !(detp > 1e-18) || !(detp > 1e-14 * sh0_sh2)) {
        return degenerate_side(n_h);
    }
    double inv_detp = 1.0 / detp;
    double ip00 = sh2 * inv_detp;
    double ip01 = -sh1 * inv_detp;
    double ip11 = sh0 * inv_detp;

    double bp0 = ip00 * th0 + ip01 * th1;
    double bp1 = ip01 * th0 + ip11 * th1;

    /* 3x3 symmetric Cholesky inverse of G_q with positive pivot guards */
    if (!(sb0 > 1e-18)) {
        return degenerate_side(n_h);
    }
    double L00 = sqrt(sb0);
    double L10 = sb1 / L00;
    double L20 = sb2 / L00;
    double p1 = sb2 - L10 * L10;
    if (!(p1 > 1e-18) || !(p1 > 1e-14 * sb2)) {
        return degenerate_side(n_h);
    }
    double L11 = sqrt(p1);
    double L21 = (sb3 - L20 * L10) / L11;
    double p2 = sb4 - L20 * L20 - L21 * L21;
    if (!(p2 > 1e-18) || !(p2 > 1e-14 * sb4)) {
        return degenerate_side(n_h);
    }
    double L22 = sqrt(p2);

    double I00 = 1.0 / L00;
    double I11 = 1.0 / L11;
    double I22 = 1.0 / L22;
    double I10 = -L10 * I00 * I11;
    double I21 = -L21 * I11 * I22;
    double I20 = -(L20 * I00 + L21 * I10) * I22;

    double iq00 = I00 * I00 + I10 * I10 + I20 * I20;
    double iq01 = I10 * I11 + I20 * I21;
    double iq02 = I20 * I22;
    double iq11 = I11 * I11 + I21 * I21;
    double iq12 = I21 * I22;
    double iq22 = I22 * I22;

    double bq0 = iq00 * tb0 + iq01 * tb1 + iq02 * tb2;
    double bq1 = iq01 * tb0 + iq11 * tb1 + iq12 * tb2;
    double bq2 = iq02 * tb0 + iq12 * tb1 + iq22 * tb2;

    double gamma = ip00 * sh2 + ip01 * sh3;
    double mu_cl = bp0;
    double mu_bc = bp0 - bq2 * gamma;

    /* Pass 2: Variance sandwich */
    double v_cl = 0.0;
    double v_rb = 0.0;

    if (vce == 2) {
        const double eps_sqrt = 1.4901161193847656e-8;
        const uint64_t cap = (nnmatch < neff - 1) ? nnmatch : (neff - 1);
        const double *xs = X + lo;
        const double *ys = Y + lo;
        if (kernel == 0) { PASS2_NN_BODY(kweight_tri); }
        else if (kernel == 1) { PASS2_NN_BODY(kweight_epa); }
        else { PASS2_NN_BODY(kweight_uni); }
    } else {
        double two_ip01 = 2.0 * ip01;
        double a0 = iq00;
        double a1 = 2.0 * iq01;
        double a2 = iq11 + 2.0 * iq02;
        double a3 = 2.0 * iq12;
        double a4 = iq22;
        const double hfloor = 1e-8;

        if (vce == 0) {
            if (kernel == 0) { PASS2_HC_BODY(kweight_tri, 1, 0); }
            else if (kernel == 1) { PASS2_HC_BODY(kweight_epa, 1, 0); }
            else { PASS2_HC_BODY(kweight_uni, 1, 0); }
        } else if (vce == 1) {
            if (kernel == 0) { PASS2_HC_BODY(kweight_tri, 1, 1); }
            else if (kernel == 1) { PASS2_HC_BODY(kweight_epa, 1, 1); }
            else { PASS2_HC_BODY(kweight_uni, 1, 1); }
        } else {
            if (kernel == 0) { PASS2_HC_BODY(kweight_tri, 0, 0); }
            else if (kernel == 1) { PASS2_HC_BODY(kweight_epa, 0, 0); }
            else { PASS2_HC_BODY(kweight_uni, 0, 0); }
        }
        if (vce == 4) {
            v_cl *= (double)n_h / (double)(n_h - 2);
            v_rb *= (double)neff / (double)(neff - 3);
        }
    }

    SideOut out = {mu_cl, mu_bc, v_cl, v_rb, n_h};
    return out;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input.bin> <output.bin>\n", argv[0]);
        return 1;
    }

    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) return 2;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(InHeader)) {
        close(fd);
        return 2;
    }
    void *in_map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (in_map == MAP_FAILED) return 3;

    const uint64_t file_size = (uint64_t)st.st_size;
    const InHeader *hdr = (const InHeader *)in_map;
    if (hdr->magic != MAGIC_IN) {
        munmap(in_map, (size_t)st.st_size);
        return 6;
    }

    const uint64_t n_obs = hdr->n_obs;
    const uint64_t n_queries = hdr->n_queries;
    const uint64_t repeats = hdr->repeats ? hdr->repeats : 1;

    /* Strict overflow-safe header & file bounds validation */
    if (n_obs > file_size / sizeof(double)) {
        munmap(in_map, (size_t)st.st_size);
        return 8;
    }
    const uint64_t obs_bytes = n_obs * sizeof(double);
    if (hdr->x_offset < sizeof(InHeader) || hdr->x_offset > file_size - obs_bytes ||
        hdr->y_offset < sizeof(InHeader) || hdr->y_offset > file_size - obs_bytes) {
        munmap(in_map, (size_t)st.st_size);
        return 8;
    }
    if (n_queries > file_size / sizeof(RdQuery) ||
        n_queries > (1ULL << 26) ||
        n_queries > (SIZE_MAX - sizeof(OutHeader)) / sizeof(RdResult)) {
        munmap(in_map, (size_t)st.st_size);
        return 8;
    }
    const uint64_t q_bytes = n_queries * sizeof(RdQuery);
    if (hdr->q_offset < sizeof(InHeader) || hdr->q_offset > file_size - q_bytes) {
        munmap(in_map, (size_t)st.st_size);
        return 8;
    }

    const double *X = (const double *)((const uint8_t *)in_map + hdr->x_offset);
    const double *Y = (const double *)((const uint8_t *)in_map + hdr->y_offset);
    const RdQuery *queries = (const RdQuery *)((const uint8_t *)in_map + hdr->q_offset);

    /* Validate query enum codes before timed loop */
    for (uint64_t q = 0; q < n_queries; q++) {
        if (queries[q].kernel > 2 || queries[q].vce > 4 ||
            (queries[q].vce == 2 && queries[q].nnmatch == 0)) {
            munmap(in_map, (size_t)st.st_size);
            return 9;
        }
    }

    const size_t out_bytes = sizeof(OutHeader) + (size_t)n_queries * sizeof(RdResult);
    uint8_t *out_buf = (uint8_t *)calloc(1, out_bytes);
    if (!out_buf) {
        munmap(in_map, (size_t)st.st_size);
        return 7;
    }
    OutHeader *ohdr = (OutHeader *)out_buf;
    RdResult *results = (RdResult *)(out_buf + sizeof(OutHeader));

    const uint64_t freq = read_cntfrq();
    const uint64_t t0 = read_cntvct();

    for (uint64_t r = 0; r < repeats; r++) {
        for (uint64_t q = 0; q < n_queries; q++) {
            const RdQuery *qr = &queries[q];
            const double c = qr->c;
            const double dmax_l = (qr->b_l >= qr->h_l) ? qr->b_l : qr->h_l;
            const double dmax_r = (qr->b_r >= qr->h_r) ? qr->b_r : qr->h_r;

            uint64_t cut_idx = lower_bound_f64(X, 0, n_obs, c);
            uint64_t lo_l = lower_bound_f64(X, 0, cut_idx, c - dmax_l);
            uint64_t hi_r = upper_bound_f64(X, cut_idx, n_obs, c + dmax_r);

            SideOut sl = solve_side(X, Y, lo_l, cut_idx, c, qr->h_l, qr->b_l, qr->kernel, qr->vce, qr->nnmatch, 0);
            SideOut sr = solve_side(X, Y, cut_idx, hi_r, c, qr->h_r, qr->b_r, qr->kernel, qr->vce, qr->nnmatch, 1);

            double tau_conv = sr.mu_cl - sl.mu_cl;
            double tau_bc = sr.mu_bc - sl.mu_bc;
            double se_conv = sqrt(sl.v_cl + sr.v_cl);
            double se_rb = sqrt(sl.v_rb + sr.v_rb);

            results[q].tau_conv = tau_conv;
            results[q].tau_bc = tau_bc;
            results[q].se_conv = se_conv;
            results[q].se_rb = se_rb;
            results[q].z_conv = tau_conv / se_conv;
            results[q].z_rb = tau_bc / se_rb;
            results[q].n_eff_l = (double)sl.n_h;
            results[q].n_eff_r = (double)sr.n_h;
        }
    }

    const uint64_t t1 = read_cntvct();
    const uint64_t ticks = t1 - t0;

    ohdr->magic = MAGIC_OUT;
    ohdr->n_queries = n_queries;
    ohdr->compute_ticks = ticks;
    ohdr->cntfrq_hz = freq;
    ohdr->n_obs = n_obs;
    ohdr->repeats = repeats;

    int ofd = open(argv[2], O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) return 4;
    size_t written = 0;
    while (written < out_bytes) {
        ssize_t w = write(ofd, out_buf + written, out_bytes - written);
        if (w <= 0) {
            close(ofd);
            return 5;
        }
        written += (size_t)w;
    }
    close(ofd);

    uint64_t sec = ticks / freq;
    uint64_t rem = ticks % freq;
    uint64_t compute_ns = sec * 1000000000ULL + (rem * 1000000000ULL) / freq;
    if (n_queries > 0) {
        printf("tau_conv=%.17g\ntau_bc=%.17g\nse_conv=%.17g\nse_rb=%.17g\nz_conv=%.17g\nz_rb=%.17g\n"
               "n_eff_l=%.0f\nn_eff_r=%.0f\n",
               results[0].tau_conv, results[0].tau_bc, results[0].se_conv, results[0].se_rb,
               results[0].z_conv, results[0].z_rb, results[0].n_eff_l, results[0].n_eff_r);
    }
    printf("n_queries=%llu\ncompute_ticks=%llu\ncntfrq_hz=%llu\ncompute_ns=%llu\n",
           (unsigned long long)n_queries, (unsigned long long)ticks,
           (unsigned long long)freq, (unsigned long long)compute_ns);

    free(out_buf);
    munmap(in_map, (size_t)st.st_size);
    return 0;
}
