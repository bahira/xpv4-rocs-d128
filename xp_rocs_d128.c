/* XPv4 D=128 on the ROCS / Tanimoto-3D lifting with Dinkelbach iteration.
   127-d feature vectors x_t are lifted to D=128:
       K_t = [ x_t , -||x_t||^2 ]
       Q(tau) = [ (1+tau) q , tau ]
   so  <Q(tau),K_t> = (1+tau)<q,x_t> - tau||x_t||^2, and
       <Q(tau),K_t> > tau||q||^2  <=>  ROCS(q,x_t) > tau
   with ROCS = <q,x> / (||q||^2 + ||x||^2 - <q,x>). Dinkelbach iterates the XPv4
   argmax to reach the global best ratio. Pruning uses the exact dual bound
       UB(B) = min( sum_d max(Q_d L_B[d], Q_d U_B[d]),  <Q,mu_B> + |Q| R_B )
   both provably >= max_t <Q,K_t>. Checked against a brute-force FP32 oracle. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define D 128
#define DIN 127
#define N_TOK (1u << 20)
#define PAGE 256
#define CHUNK 16
#define N_PAGES (N_TOK / PAGE)
#define N_CHUNKS (N_TOK / CHUNK)

static uint64_t rng = 0x243F6A8885A308D3ULL;
static uint64_t xs(void) {
    uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float urand(void) { return (float)((xs() >> 40) * (1.0 / 16777216.0)); }
static float nrand(void) { float u = urand(); if (u < 1e-7f) u = 1e-7f; return sqrtf(-2.0f * logf(u)) * cosf(6.283185307f * urand()); }
static double now_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6; }

static float  *K;        /* lifted keys, N*D */
static float   Q[D], Qn;  /* current lifted query */
static float   q[DIN], nq2;
static float   inv_sqrt_d;

typedef struct { float L[D], U[D]; float mu[D]; float radius; } Block;
static Block *pages, *chunks;

static inline float dot128(const float *a, const float *b) { float s = 0; for (int d = 0; d < D; d++) s += a[d] * b[d]; return s; }
static inline float exact_lift(uint32_t t) { return dot128(Q, K + (size_t)t * D); }
static inline float block_mean(const Block *b) { return dot128(Q, b->mu); }
static inline float block_ub(const Block *b) {
    float box = 0, m = 0;
    for (int d = 0; d < D; d++) { float v = (Q[d] >= 0) ? Q[d] * b->U[d] : Q[d] * b->L[d]; box += v; m += Q[d] * b->mu[d]; }
    float ball = m + Qn * b->radius;
    return (box < ball ? box : ball);
}
static inline float rocs(uint32_t t) {
    const float *k = K + (size_t)t * D;
    float dot = 0; for (int d = 0; d < DIN; d++) dot += q[d] * k[d];
    float nx2 = -k[DIN];
    float den = nq2 + nx2 - dot;
    return (den > 1e-12f) ? dot / den : 0.0f;
}

static void set_tau(float tau) {
    for (int d = 0; d < DIN; d++) Q[d] = (1.0f + tau) * q[d];
    Q[DIN] = tau;
    Qn = sqrtf(dot128(Q, Q));
}

/* one XPv4 argmax + partition function at the current Q */
static void xpv4_query(float dp, float dc, uint32_t *out_arg, float *out_logZ, float *out_mean) {
    typedef struct { float s; uint32_t p; } Cand;
    Cand top[8]; for (int k = 0; k < 8; k++) { top[k].s = -1e30f; top[k].p = 0; }
    for (uint32_t p = 0; p < N_PAGES; p++) { float ub = block_ub(&pages[p]); if (ub > top[7].s) { int pos = 7; while (pos > 0 && ub > top[pos - 1].s) { top[pos] = top[pos - 1]; pos--; } top[pos].s = ub; top[pos].p = p; } }
    float m_best = -1e30f; uint32_t arg_best = 0;
    for (int k = 0; k < 8; k++) { uint32_t p = top[k].p; for (uint32_t i = 0; i < PAGE; i++) { uint32_t t = p * PAGE + i; float s = exact_lift(t); if (s > m_best) { m_best = s; arg_best = t; } } }
    double sum = 0.0, acc[D]; memset(acc, 0, sizeof(acc));
    float l0max = -1e30f; uint32_t l0arg = 0;
    for (uint32_t p = 0; p < N_PAGES; p++) {
        const Block *b = &pages[p]; float ub = block_ub(b);
        if (ub < m_best - dp) {
            float ms = block_mean(b); double w = PAGE * exp((double)(ms - m_best)); sum += w;
            for (int d = 0; d < D; d++) acc[d] += w * (double)b->mu[d];
            continue;
        }
        for (uint32_t c = 0; c < PAGE / CHUNK; c++) {
            uint32_t g = p * (PAGE / CHUNK) + c; const Block *cb = &chunks[g]; float cub = block_ub(cb);
            if (cub < m_best - dc) {
                float ms = block_mean(cb); double w = CHUNK * exp((double)(ms - m_best)); sum += w;
                for (int d = 0; d < D; d++) acc[d] += w * (double)cb->mu[d];
                continue;
            }
            for (uint32_t i = 0; i < CHUNK; i++) {
                uint32_t t = g * CHUNK + i; float s = exact_lift(t); if (s > l0max) { l0max = s; l0arg = t; }
                double w = exp((double)(s - m_best)); sum += w;
                const float *k = K + (size_t)t * D; for (int d = 0; d < D; d++) acc[d] += w * (double)k[d];
            }
        }
    }
    *out_arg = (l0max > m_best) ? l0arg : arg_best;
    *out_logZ = m_best + (float)log(sum);
    for (int d = 0; d < D; d++) out_mean[d] = (float)(acc[d] / sum);
}

int main(void) {
    double sigma = 0.1;
    if (getenv("SIGMA")) sigma = atof(getenv("SIGMA"));
    float dp = 1.0f, dc = 0.5f;
    if (getenv("DP")) dp = (float)atof(getenv("DP"));
    if (getenv("DC")) dc = (float)atof(getenv("DC"));
    inv_sqrt_d = 1.0f / sqrtf((float)D);

    K = malloc((size_t)N_TOK * D * sizeof(float));
    pages = malloc((size_t)N_PAGES * sizeof(Block));
    chunks = malloc((size_t)N_CHUNKS * sizeof(Block));
    if (!K || !pages || !chunks) { fprintf(stderr, "OOM\n"); return 1; }

    double tb = now_ms();
    for (int d = 0; d < DIN; d++) q[d] = fabsf(nrand());
    nq2 = 0; for (int d = 0; d < DIN; d++) nq2 += q[d] * q[d];
    float proto[DIN];
    for (uint32_t p = 0; p < N_PAGES; p++) {
        for (int d = 0; d < DIN; d++) proto[d] = fabsf(nrand());
        for (uint32_t i = 0; i < PAGE; i++) {
            uint32_t t = p * PAGE + i; float *k = K + (size_t)t * D; float n2 = 0;
            for (int d = 0; d < DIN; d++) { k[d] = proto[d] + (float)sigma * fabsf(nrand()); n2 += k[d] * k[d]; }
            k[DIN] = -n2;
        }
    }
    uint32_t needle = 123456, np = needle / PAGE;
    for (uint32_t i = 0; i < PAGE; i++) {
        uint32_t t = np * PAGE + i; float *k = K + (size_t)t * D; float n2 = 0;
        for (int d = 0; d < DIN; d++) { k[d] = q[d] + (float)sigma * fabsf(nrand()); n2 += k[d] * k[d]; }
        k[DIN] = -n2;
    }
    {
        float *k = K + (size_t)needle * D; float n2 = 0;
        for (int d = 0; d < DIN; d++) { k[d] = q[d]; n2 += q[d] * q[d]; }
        k[DIN] = -n2;
    }
    for (uint32_t g = 0; g < N_CHUNKS; g++) {
        Block *b = &chunks[g]; uint32_t first = g * CHUNK;
        for (int d = 0; d < D; d++) { b->L[d] = 1e30f; b->U[d] = -1e30f; b->mu[d] = 0; }
        for (uint32_t i = 0; i < CHUNK; i++) { const float *k = K + (size_t)(first + i) * D; for (int d = 0; d < D; d++) { if (k[d] < b->L[d]) b->L[d] = k[d]; if (k[d] > b->U[d]) b->U[d] = k[d]; b->mu[d] += k[d]; } }
        for (int d = 0; d < D; d++) b->mu[d] /= CHUNK;
        float r2 = 0;
        for (uint32_t i = 0; i < CHUNK; i++) { const float *k = K + (size_t)(first + i) * D; float r = 0; for (int d = 0; d < D; d++) { float df = k[d] - b->mu[d]; r += df * df; } if (r > r2) r2 = r; }
        b->radius = sqrtf(r2) * (1.0f + 1e-6f);
    }
    for (uint32_t p = 0; p < N_PAGES; p++) {
        Block *b = &pages[p]; uint32_t first = p * PAGE;
        for (int d = 0; d < D; d++) { b->L[d] = 1e30f; b->U[d] = -1e30f; b->mu[d] = 0; }
        for (uint32_t i = 0; i < PAGE; i++) { const float *k = K + (size_t)(first + i) * D; for (int d = 0; d < D; d++) { if (k[d] < b->L[d]) b->L[d] = k[d]; if (k[d] > b->U[d]) b->U[d] = k[d]; b->mu[d] += k[d]; } }
        for (int d = 0; d < D; d++) b->mu[d] /= PAGE;
        float r2 = 0;
        for (uint32_t i = 0; i < PAGE; i++) { const float *k = K + (size_t)(first + i) * D; float r = 0; for (int d = 0; d < D; d++) { float df = k[d] - b->mu[d]; r += df * df; } if (r > r2) r2 = r; }
        b->radius = sqrtf(r2) * (1.0f + 1e-6f);
    }
    double dtb = now_ms() - tb;

    /* brute-force Tanimoto oracle */
    double t0 = now_ms();
    float rmax = -1e30f; uint32_t rarg = 0;
    for (uint32_t t = 0; t < N_TOK; t++) { float r = rocs(t); if (r > rmax) { rmax = r; rarg = t; } }
    double dtr = now_ms() - t0;

    /* Dinkelbach: tau_{k+1} = ROCS(argmax <Q(tau_k),K>) */
    t0 = now_ms();
    float tau = 0.0f; uint32_t xarg = 0; int iters = 0;
    for (int it = 0; it < 8; it++) {
        set_tau(tau);
        float mz; float mean[D];
        xpv4_query(dp, dc, &xarg, &mz, mean);
        float tnew = rocs(xarg);
        iters++;
        if (fabsf(tnew - tau) < 1e-6f) { tau = tnew; break; }
        tau = tnew;
    }
    double dt_xp = now_ms() - t0;

    /* softmax at the final tau: XPv4 vs brute force over the same lifted scores */
    set_tau(tau);
    uint32_t xarg2; float xlz, xmean[D];
    xpv4_query(dp, dc, &xarg2, &xlz, xmean);
    float mx = -1e30f;
    for (uint32_t t = 0; t < N_TOK; t++) { float s = exact_lift(t); if (s > mx) mx = s; }
    double sum = 0.0, acc[D]; memset(acc, 0, sizeof(acc));
    for (uint32_t t = 0; t < N_TOK; t++) {
        float s = exact_lift(t); double w = exp((double)(s - mx)); sum += w;
        const float *k = K + (size_t)t * D; for (int d = 0; d < D; d++) acc[d] += w * (double)k[d];
    }
    float bf_mean[D], bf_logZ = mx + (float)log(sum);
    for (int d = 0; d < D; d++) bf_mean[d] = (float)(acc[d] / sum);
    double dot = 0, na = 0, nb = 0;
    for (int d = 0; d < D; d++) { dot += (double)xmean[d] * bf_mean[d]; na += (double)xmean[d] * xmean[d]; nb += (double)bf_mean[d] * bf_mean[d]; }
    float cos = (float)(dot / (sqrt(na) * sqrt(nb)));

    /* bound safety at the final tau */
    long viol = 0;
    for (uint32_t p = 0; p < N_PAGES; p++) { float ub = block_ub(&pages[p]); for (uint32_t i = 0; i < PAGE; i++) if (exact_lift(p * PAGE + i) > ub + 1e-3f) viol++; }
    for (uint32_t g = 0; g < N_CHUNKS; g++) { float ub = block_ub(&chunks[g]); for (uint32_t i = 0; i < CHUNK; i++) if (exact_lift(g * CHUNK + i) > ub + 1e-3f) viol++; }

    printf("Build+index: %.1f ms (D=%d=%d+norm, N=%u, sigma=%.3f)\n", dtb, D, DIN, N_TOK, sigma);
    printf("Brute force Tanimoto: %.1f ms  max_ratio=%.6f arg=%u (needle=%u)\n", dtr, rmax, rarg, needle);
    printf("XPv4 Dinkelbach: %.1f ms | %d iters tau=%.6f arg=%u | hits=%d/1 | dtau=%.2e\n",
           dt_xp, iters, tau, xarg, xarg == rarg ? 1 : 0, fabsf(tau - rmax));
    printf("Softmax at tau: cos=%.6f dlogZ=%.6f\n", cos, fabsf(xlz - bf_logZ));
    printf("Bound check (UB >= true max): %ld violations over %d blocks\n", viol, N_PAGES + N_CHUNKS);
    return (viol == 0 && xarg == rarg) ? 0 : 1;
}
