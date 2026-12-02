#include <immintrin.h>
#include <math.h>
#include <stdint.h>

typedef struct {
  int n, c, h1, h2;
  double theta;
  const double *gwT, *gb;           /* gate: [n][8] padded, [8] */
  const float *ew, *eb, *eo, *ec;   /* experts: [c][n][32], [c][32], [c][32], [c] */
  const float *w0, *b0, *w1, *b1;   /* MLP: [n][h1], [h1], [h1][h2], [h2] */
  const float *w2p, *b2p;           /* MLP out: [h2][8] padded, [8] */
  double tau;                       /* gate-ratio threshold that flags a likely slow path */
} SP;

#define AI static inline __attribute__((always_inline))

AI float hsum(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_movehdup_ps(s));
  return _mm_cvtss_f32(s);
}

AI void gate(const SP *p, const float *x, double *l) {
  __m256d a[8];
  for (int t = 0; t < 8; t++) a[t] = _mm256_setzero_pd();
  const double *w = p->gwT;
  int i = 0, n = p->n;
  for (; i + 3 < n; i += 4)
    for (int u = 0; u < 4; u++) {
      __m256d xv = _mm256_set1_pd((double)x[i + u]);
      a[2 * u] = _mm256_fmadd_pd(xv, _mm256_load_pd(w + (i + u) * 8), a[2 * u]);
      a[2 * u + 1] = _mm256_fmadd_pd(xv, _mm256_load_pd(w + (i + u) * 8 + 4), a[2 * u + 1]);
    }
  for (; i < n; i++) {
    __m256d xv = _mm256_set1_pd((double)x[i]);
    a[0] = _mm256_fmadd_pd(xv, _mm256_load_pd(w + i * 8), a[0]);
    a[1] = _mm256_fmadd_pd(xv, _mm256_load_pd(w + i * 8 + 4), a[1]);
  }
  __m256d lo = _mm256_add_pd(_mm256_add_pd(a[0], a[2]), _mm256_add_pd(a[4], a[6]));
  __m256d hi = _mm256_add_pd(_mm256_add_pd(a[1], a[3]), _mm256_add_pd(a[5], a[7]));
  _mm256_storeu_pd(l, _mm256_add_pd(lo, _mm256_load_pd(p->gb)));
  _mm256_storeu_pd(l + 4, _mm256_add_pd(hi, _mm256_load_pd(p->gb + 4)));
}

/* Rank all experts by gate logit; ties go to the higher index, as in the reference C. */
AI void rank(const double *l, int c, int *ord) {
  double g[8];
  for (int j = 0; j < c; j++) g[j] = l[j];
  for (int q = 0; q < c; q++) {
    int j = 0;
    for (int i = 1; i < c; i++) if (g[i] >= g[j]) j = i;
    ord[q] = j;
    g[j] = -INFINITY;
  }
}

AI float head(const SP *p, int j, __m256 h0, __m256 h1, __m256 h2, __m256 h3) {
  const float *b = p->eb + j * 32, *o = p->eo + j * 32;
  const __m256 z = _mm256_setzero_ps();
  h0 = _mm256_max_ps(_mm256_add_ps(h0, _mm256_load_ps(b)), z);
  h1 = _mm256_max_ps(_mm256_add_ps(h1, _mm256_load_ps(b + 8)), z);
  h2 = _mm256_max_ps(_mm256_add_ps(h2, _mm256_load_ps(b + 16)), z);
  h3 = _mm256_max_ps(_mm256_add_ps(h3, _mm256_load_ps(b + 24)), z);
  __m256 s = _mm256_mul_ps(h0, _mm256_load_ps(o));
  s = _mm256_fmadd_ps(h1, _mm256_load_ps(o + 8), s);
  s = _mm256_fmadd_ps(h2, _mm256_load_ps(o + 16), s);
  s = _mm256_fmadd_ps(h3, _mm256_load_ps(o + 24), s);
  float logit = hsum(s) + p->ec[j];
  return 1.0f / (1.0f + expf(-logit));
}

/* One expert, even/odd inputs split into two accumulator sets to halve the FMA chain.
   pa/pb (may be NULL) are other experts whose matching rows are prefetched in the same pass. */
AI float expert1_pf(const SP *p, const float *x, int j, const char *pa, const char *pb);
AI float expert1(const SP *p, const float *x, int j) { return expert1_pf(p, x, j, 0, 0); }
AI float expert1_pf(const SP *p, const float *x, int j, const char *pa, const char *pb) {
  const float *w = p->ew + (size_t)j * p->n * 32;
  __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
  int i = 0, n = p->n;
  for (; i + 1 < n; i += 2) {
    __m256 xa = _mm256_set1_ps(x[i]), xb = _mm256_set1_ps(x[i + 1]);
    const float *r = w + i * 32;
    if (pa) for (int c = 0; c < 256; c += 64) _mm_prefetch(pa + i * 128 + c, _MM_HINT_T0);
    if (pb) for (int c = 0; c < 256; c += 64) _mm_prefetch(pb + i * 128 + c, _MM_HINT_T0);
    a0 = _mm256_fmadd_ps(xa, _mm256_load_ps(r), a0);
    a1 = _mm256_fmadd_ps(xa, _mm256_load_ps(r + 8), a1);
    a2 = _mm256_fmadd_ps(xa, _mm256_load_ps(r + 16), a2);
    a3 = _mm256_fmadd_ps(xa, _mm256_load_ps(r + 24), a3);
    b0 = _mm256_fmadd_ps(xb, _mm256_load_ps(r + 32), b0);
    b1 = _mm256_fmadd_ps(xb, _mm256_load_ps(r + 40), b1);
    b2 = _mm256_fmadd_ps(xb, _mm256_load_ps(r + 48), b2);
    b3 = _mm256_fmadd_ps(xb, _mm256_load_ps(r + 56), b3);
  }
  for (; i < n; i++) {
    __m256 xa = _mm256_set1_ps(x[i]);
    const float *r = w + i * 32;
    a0 = _mm256_fmadd_ps(xa, _mm256_load_ps(r), a0);
    a1 = _mm256_fmadd_ps(xa, _mm256_load_ps(r + 8), a1);
    a2 = _mm256_fmadd_ps(xa, _mm256_load_ps(r + 16), a2);
    a3 = _mm256_fmadd_ps(xa, _mm256_load_ps(r + 24), a3);
  }
  return head(p, j, _mm256_add_ps(a0, b0), _mm256_add_ps(a1, b1),
              _mm256_add_ps(a2, b2), _mm256_add_ps(a3, b3));
}

/* Two experts fused: each x[i] broadcast once feeds both experts' hidden layers. */
AI void expert2(const SP *p, const float *x, int ja, int jb, float *s) {
  const float *wa = p->ew + (size_t)ja * p->n * 32, *wb = p->ew + (size_t)jb * p->n * 32;
  __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
  for (int i = 0; i < p->n; i++) {
    __m256 xi = _mm256_set1_ps(x[i]);
    const float *ra = wa + i * 32, *rb = wb + i * 32;
    a0 = _mm256_fmadd_ps(xi, _mm256_load_ps(ra), a0);
    a1 = _mm256_fmadd_ps(xi, _mm256_load_ps(ra + 8), a1);
    a2 = _mm256_fmadd_ps(xi, _mm256_load_ps(ra + 16), a2);
    a3 = _mm256_fmadd_ps(xi, _mm256_load_ps(ra + 24), a3);
    b0 = _mm256_fmadd_ps(xi, _mm256_load_ps(rb), b0);
    b1 = _mm256_fmadd_ps(xi, _mm256_load_ps(rb + 8), b1);
    b2 = _mm256_fmadd_ps(xi, _mm256_load_ps(rb + 16), b2);
    b3 = _mm256_fmadd_ps(xi, _mm256_load_ps(rb + 24), b3);
  }
  s[0] = head(p, ja, a0, a1, a2, a3);
  s[1] = head(p, jb, b0, b1, b2, b3);
}

AI void expert3(const SP *p, const float *x, int ja, int jb, int jc, float *s) {
  const float *wa = p->ew + (size_t)ja * p->n * 32, *wb = p->ew + (size_t)jb * p->n * 32,
              *wc = p->ew + (size_t)jc * p->n * 32;
  __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0,
         c0 = a0, c1 = a0, c2 = a0, c3 = a0;
  for (int i = 0; i < p->n; i++) {
    __m256 xi = _mm256_set1_ps(x[i]);
    const float *ra = wa + i * 32, *rb = wb + i * 32, *rc = wc + i * 32;
    a0 = _mm256_fmadd_ps(xi, _mm256_load_ps(ra), a0);
    a1 = _mm256_fmadd_ps(xi, _mm256_load_ps(ra + 8), a1);
    a2 = _mm256_fmadd_ps(xi, _mm256_load_ps(ra + 16), a2);
    a3 = _mm256_fmadd_ps(xi, _mm256_load_ps(ra + 24), a3);
    b0 = _mm256_fmadd_ps(xi, _mm256_load_ps(rb), b0);
    b1 = _mm256_fmadd_ps(xi, _mm256_load_ps(rb + 8), b1);
    b2 = _mm256_fmadd_ps(xi, _mm256_load_ps(rb + 16), b2);
    b3 = _mm256_fmadd_ps(xi, _mm256_load_ps(rb + 24), b3);
    c0 = _mm256_fmadd_ps(xi, _mm256_load_ps(rc), c0);
    c1 = _mm256_fmadd_ps(xi, _mm256_load_ps(rc + 8), c1);
    c2 = _mm256_fmadd_ps(xi, _mm256_load_ps(rc + 16), c2);
    c3 = _mm256_fmadd_ps(xi, _mm256_load_ps(rc + 24), c3);
  }
  s[0] = head(p, ja, a0, a1, a2, a3);
  s[1] = head(p, jb, b0, b1, b2, b3);
  s[2] = head(p, jc, c0, c1, c2, c3);
}

/* Same update order and tie rule as the reference: best starts at class 0 with score 0. */
AI void take(int j, double score, int *best, double *best_score) {
  if (score > *best_score || (score == *best_score && j < *best)) { *best = j; *best_score = score; }
}

/* mode 0: run all k selected experts fused.
   mode 1: early exit after the top expert, then run the remaining k-1 fused.
   mode 2: early exit checked after every expert, experts run one at a time. */
AI int moe(const SP *p, const float *x, int k, int mode) {
  double l[8];
  int o[8];
  gate(p, x, l);
  rank(l, p->c, o);
  double lmax = l[o[0]];
  int best = 0;
  double bs = 0.0;
  if (mode >= 3) {
    double w1 = exp(l[o[1]] - lmax);
    int slow = w1 > p->tau;
    if (mode == 3 && slow) {
      float s2[2];
      expert2(p, x, o[0], o[1], s2);
      take(o[0], 1.0 * s2[0], &best, &bs);
      take(o[1], w1 * s2[1], &best, &bs);
    } else {
      const char *pa = 0, *pb = 0;
      if (mode == 4 && slow) {
        pa = (const char *)(p->ew + (size_t)o[1] * p->n * 32);
        if (k == 3) pb = (const char *)(p->ew + (size_t)o[2] * p->n * 32);
      }
      take(o[0], 1.0 * expert1_pf(p, x, o[0], pa, pb), &best, &bs);
      if (bs > w1) return best;
      take(o[1], w1 * expert1(p, x, o[1]), &best, &bs);
    }
    if (k == 2) return best;
    double w2 = exp(l[o[2]] - lmax);
    if (bs > w2) return best;
    take(o[2], w2 * expert1(p, x, o[2]), &best, &bs);
    return best;
  }
  if (mode == 0) {
    float s[3];
    if (k == 2) expert2(p, x, o[0], o[1], s);
    else expert3(p, x, o[0], o[1], o[2], s);
    for (int q = 0; q < k; q++) take(o[q], exp(l[o[q]] - lmax) * s[q], &best, &bs);
    return best;
  }
  take(o[0], 1.0 * expert1(p, x, o[0]), &best, &bs);
  double w1 = exp(l[o[1]] - lmax);
  /* Sigmoid <= 1, so no remaining expert can score above its gate weight. */
  if (bs > w1) return best;
  if (k == 2) { take(o[1], w1 * expert1(p, x, o[1]), &best, &bs); return best; }
  double w2 = exp(l[o[2]] - lmax);
  if (mode == 1) {
    float s[2];
    expert2(p, x, o[1], o[2], s);
    take(o[1], w1 * s[0], &best, &bs);
    take(o[2], w2 * s[1], &best, &bs);
    return best;
  }
  take(o[1], w1 * expert1(p, x, o[1]), &best, &bs);
  if (bs > w2) return best;
  take(o[2], w2 * expert1(p, x, o[2]), &best, &bs);
  return best;
}

int fixed2_fused(const SP *p, const float *x, double r) { (void)r; return moe(p, x, 2, 0); }
int fixed3_fused(const SP *p, const float *x, double r) { (void)r; return moe(p, x, 3, 0); }
int adaptive_fused(const SP *p, const float *x, double r) { return moe(p, x, r < p->theta ? 3 : 2, 0); }
int fixed2_fused_ee(const SP *p, const float *x, double r) { (void)r; return moe(p, x, 2, 1); }
int adaptive_fused_ee(const SP *p, const float *x, double r) { return moe(p, x, r < p->theta ? 3 : 2, 1); }
int adaptive_fused_ee_seq(const SP *p, const float *x, double r) { return moe(p, x, r < p->theta ? 3 : 2, 2); }
int adaptive_spec(const SP *p, const float *x, double r) { return moe(p, x, r < p->theta ? 3 : 2, 3); }
int adaptive_spec_pf(const SP *p, const float *x, double r) { return moe(p, x, r < p->theta ? 3 : 2, 4); }
int fixed2_spec(const SP *p, const float *x, double r) { (void)r; return moe(p, x, 2, 3); }
int fixed2_spec_pf(const SP *p, const float *x, double r) { (void)r; return moe(p, x, 2, 4); }

/* Single MLP 77-64-32-5 with the same SIMD treatment: split FMA chains in every layer. */
int mlp_simd(const SP *p, const float *x, double r) {
  (void)r;
  const int n = p->n;
  const float *w = p->w0;
  __m256 a[8];
  for (int t = 0; t < 8; t++) a[t] = _mm256_load_ps(p->b0 + 8 * t);
  for (int i = 0; i < n; i++) {
    __m256 xi = _mm256_set1_ps(x[i]);
    const float *row = w + i * 64;
    for (int t = 0; t < 8; t++) a[t] = _mm256_fmadd_ps(xi, _mm256_load_ps(row + 8 * t), a[t]);
  }
  float h[64] __attribute__((aligned(32)));
  const __m256 zero = _mm256_setzero_ps();
  for (int t = 0; t < 8; t++) _mm256_store_ps(h + 8 * t, _mm256_max_ps(a[t], zero));
  __m256 u0 = _mm256_load_ps(p->b1), u1 = _mm256_load_ps(p->b1 + 8), u2 = _mm256_load_ps(p->b1 + 16),
         u3 = _mm256_load_ps(p->b1 + 24);
  __m256 v0 = zero, v1 = zero, v2 = zero, v3 = zero;
  for (int i = 0; i < 64; i += 2) {
    __m256 ha = _mm256_set1_ps(h[i]), hb = _mm256_set1_ps(h[i + 1]);
    const float *ra = p->w1 + i * 32, *rb = ra + 32;
    u0 = _mm256_fmadd_ps(ha, _mm256_load_ps(ra), u0);
    u1 = _mm256_fmadd_ps(ha, _mm256_load_ps(ra + 8), u1);
    u2 = _mm256_fmadd_ps(ha, _mm256_load_ps(ra + 16), u2);
    u3 = _mm256_fmadd_ps(ha, _mm256_load_ps(ra + 24), u3);
    v0 = _mm256_fmadd_ps(hb, _mm256_load_ps(rb), v0);
    v1 = _mm256_fmadd_ps(hb, _mm256_load_ps(rb + 8), v1);
    v2 = _mm256_fmadd_ps(hb, _mm256_load_ps(rb + 16), v2);
    v3 = _mm256_fmadd_ps(hb, _mm256_load_ps(rb + 24), v3);
  }
  float g[32] __attribute__((aligned(32)));
  _mm256_store_ps(g, _mm256_max_ps(_mm256_add_ps(u0, v0), zero));
  _mm256_store_ps(g + 8, _mm256_max_ps(_mm256_add_ps(u1, v1), zero));
  _mm256_store_ps(g + 16, _mm256_max_ps(_mm256_add_ps(u2, v2), zero));
  _mm256_store_ps(g + 24, _mm256_max_ps(_mm256_add_ps(u3, v3), zero));
  __m256 o[4] = {_mm256_load_ps(p->b2p), zero, zero, zero};
  for (int i = 0; i < 32; i += 4)
    for (int t = 0; t < 4; t++)
      o[t] = _mm256_fmadd_ps(_mm256_set1_ps(g[i + t]), _mm256_load_ps(p->w2p + (i + t) * 8), o[t]);
  float z[8] __attribute__((aligned(32)));
  _mm256_store_ps(z, _mm256_add_ps(_mm256_add_ps(o[0], o[1]), _mm256_add_ps(o[2], o[3])));
  int best = 0;
  for (int j = 1; j < p->c; j++) if (z[j] > z[best]) best = j;
  return best;
}

/* Same MLP, prefetching layer-2/3 weights while layer 1 runs. */
int mlp_simd_pf(const SP *p, const float *x, double r) {
  (void)r;
  const int n = p->n;
  const float *w = p->w0;
  __m256 a[8];
  for (int t = 0; t < 8; t++) a[t] = _mm256_load_ps(p->b0 + 8 * t);
  for (int i = 0; i < n; i++) {
    __m256 xi = _mm256_set1_ps(x[i]);
    const float *row = w + i * 64;
    if (i < 34) for (int c = 0; c < 256; c += 64) _mm_prefetch((const char *)p->w1 + i * 256 + c, _MM_HINT_T0);
    else if (i == 34) for (int c = 0; c < 1024; c += 64) _mm_prefetch((const char *)p->w2p + c, _MM_HINT_T0);
    for (int t = 0; t < 8; t++) a[t] = _mm256_fmadd_ps(xi, _mm256_load_ps(row + 8 * t), a[t]);
  }
  float h[64] __attribute__((aligned(32)));
  const __m256 zero = _mm256_setzero_ps();
  for (int t = 0; t < 8; t++) _mm256_store_ps(h + 8 * t, _mm256_max_ps(a[t], zero));
  __m256 u0 = _mm256_load_ps(p->b1), u1 = _mm256_load_ps(p->b1 + 8), u2 = _mm256_load_ps(p->b1 + 16),
         u3 = _mm256_load_ps(p->b1 + 24);
  __m256 v0 = zero, v1 = zero, v2 = zero, v3 = zero;
  for (int i = 0; i < 64; i += 2) {
    __m256 ha = _mm256_set1_ps(h[i]), hb = _mm256_set1_ps(h[i + 1]);
    const float *ra = p->w1 + i * 32, *rb = ra + 32;
    u0 = _mm256_fmadd_ps(ha, _mm256_load_ps(ra), u0);
    u1 = _mm256_fmadd_ps(ha, _mm256_load_ps(ra + 8), u1);
    u2 = _mm256_fmadd_ps(ha, _mm256_load_ps(ra + 16), u2);
    u3 = _mm256_fmadd_ps(ha, _mm256_load_ps(ra + 24), u3);
    v0 = _mm256_fmadd_ps(hb, _mm256_load_ps(rb), v0);
    v1 = _mm256_fmadd_ps(hb, _mm256_load_ps(rb + 8), v1);
    v2 = _mm256_fmadd_ps(hb, _mm256_load_ps(rb + 16), v2);
    v3 = _mm256_fmadd_ps(hb, _mm256_load_ps(rb + 24), v3);
  }
  float g[32] __attribute__((aligned(32)));
  _mm256_store_ps(g, _mm256_max_ps(_mm256_add_ps(u0, v0), zero));
  _mm256_store_ps(g + 8, _mm256_max_ps(_mm256_add_ps(u1, v1), zero));
  _mm256_store_ps(g + 16, _mm256_max_ps(_mm256_add_ps(u2, v2), zero));
  _mm256_store_ps(g + 24, _mm256_max_ps(_mm256_add_ps(u3, v3), zero));
  __m256 o[4] = {_mm256_load_ps(p->b2p), zero, zero, zero};
  for (int i = 0; i < 32; i += 4)
    for (int t = 0; t < 4; t++)
      o[t] = _mm256_fmadd_ps(_mm256_set1_ps(g[i + t]), _mm256_load_ps(p->w2p + (i + t) * 8), o[t]);
  float z[8] __attribute__((aligned(32)));
  _mm256_store_ps(z, _mm256_add_ps(_mm256_add_ps(o[0], o[1]), _mm256_add_ps(o[2], o[3])));
  int best = 0;
  for (int j = 1; j < p->c; j++) if (z[j] > z[best]) best = j;
  return best;
}

/* ---- Zero-skipping variants: nonzero inputs are packed once and shared by every layer that reads x. ---- */
AI int pack_nz(const float *x, int n, int *ni, float *nx) {
  int m = 0;
  for (int i = 0; i < n; i++) { ni[m] = i; nx[m] = x[i]; m += (x[i] != 0.0f); }
  return m;
}

AI void gate_nz(const SP *p, const int *ni, const float *nx, int m, double *l) {
  __m256d a[8];
  for (int t = 0; t < 8; t++) a[t] = _mm256_setzero_pd();
  const double *w = p->gwT;
  int t = 0;
  for (; t + 3 < m; t += 4)
    for (int u = 0; u < 4; u++) {
      __m256d xv = _mm256_set1_pd((double)nx[t + u]);
      const double *r = w + ni[t + u] * 8;
      a[2 * u] = _mm256_fmadd_pd(xv, _mm256_load_pd(r), a[2 * u]);
      a[2 * u + 1] = _mm256_fmadd_pd(xv, _mm256_load_pd(r + 4), a[2 * u + 1]);
    }
  for (; t < m; t++) {
    __m256d xv = _mm256_set1_pd((double)nx[t]);
    const double *r = w + ni[t] * 8;
    a[0] = _mm256_fmadd_pd(xv, _mm256_load_pd(r), a[0]);
    a[1] = _mm256_fmadd_pd(xv, _mm256_load_pd(r + 4), a[1]);
  }
  __m256d lo = _mm256_add_pd(_mm256_add_pd(a[0], a[2]), _mm256_add_pd(a[4], a[6]));
  __m256d hi = _mm256_add_pd(_mm256_add_pd(a[1], a[3]), _mm256_add_pd(a[5], a[7]));
  _mm256_storeu_pd(l, _mm256_add_pd(lo, _mm256_load_pd(p->gb)));
  _mm256_storeu_pd(l + 4, _mm256_add_pd(hi, _mm256_load_pd(p->gb + 4)));
}

AI float expert1_nz(const SP *p, const int *ni, const float *nx, int m, int j) {
  const float *w = p->ew + (size_t)j * p->n * 32;
  __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
  int t = 0;
  for (; t + 1 < m; t += 2) {
    __m256 xa = _mm256_set1_ps(nx[t]), xb = _mm256_set1_ps(nx[t + 1]);
    const float *r = w + ni[t] * 32, *q = w + ni[t + 1] * 32;
    a0 = _mm256_fmadd_ps(xa, _mm256_load_ps(r), a0);
    a1 = _mm256_fmadd_ps(xa, _mm256_load_ps(r + 8), a1);
    a2 = _mm256_fmadd_ps(xa, _mm256_load_ps(r + 16), a2);
    a3 = _mm256_fmadd_ps(xa, _mm256_load_ps(r + 24), a3);
    b0 = _mm256_fmadd_ps(xb, _mm256_load_ps(q), b0);
    b1 = _mm256_fmadd_ps(xb, _mm256_load_ps(q + 8), b1);
    b2 = _mm256_fmadd_ps(xb, _mm256_load_ps(q + 16), b2);
    b3 = _mm256_fmadd_ps(xb, _mm256_load_ps(q + 24), b3);
  }
  if (t < m) {
    __m256 xa = _mm256_set1_ps(nx[t]);
    const float *r = w + ni[t] * 32;
    a0 = _mm256_fmadd_ps(xa, _mm256_load_ps(r), a0);
    a1 = _mm256_fmadd_ps(xa, _mm256_load_ps(r + 8), a1);
    a2 = _mm256_fmadd_ps(xa, _mm256_load_ps(r + 16), a2);
    a3 = _mm256_fmadd_ps(xa, _mm256_load_ps(r + 24), a3);
  }
  return head(p, j, _mm256_add_ps(a0, b0), _mm256_add_ps(a1, b1), _mm256_add_ps(a2, b2), _mm256_add_ps(a3, b3));
}

/* Sequential early exit (checked after every expert) on packed nonzero inputs. */
AI int moe_nz(const SP *p, const float *x, int k) {
  int ni[80], m;
  float nx[80];
  m = pack_nz(x, p->n, ni, nx);
  double l[8];
  int o[8];
  gate_nz(p, ni, nx, m, l);
  rank(l, p->c, o);
  double lmax = l[o[0]];
  int best = 0;
  double bs = 0.0;
  take(o[0], 1.0 * expert1_nz(p, ni, nx, m, o[0]), &best, &bs);
  for (int q = 1; q < k; q++) {
    double wq = exp(l[o[q]] - lmax);
    if (bs > wq) return best;
    take(o[q], wq * expert1_nz(p, ni, nx, m, o[q]), &best, &bs);
  }
  return best;
}

int adaptive_ee_nz(const SP *p, const float *x, double r) { return moe_nz(p, x, r < p->theta ? 3 : 2); }
int fixed2_ee_nz(const SP *p, const float *x, double r) { (void)r; return moe_nz(p, x, 2); }
int fixed3_ee_nz(const SP *p, const float *x, double r) { (void)r; return moe_nz(p, x, 3); }
int fixed3_fused_ee_seq(const SP *p, const float *x, double r) { (void)r; return moe(p, x, 3, 2); }

int mlp_simd_nz(const SP *p, const float *x, double r) {
  (void)r;
  int ni[80];
  float nx[80];
  int m = pack_nz(x, p->n, ni, nx);
  __m256 a[8];
  for (int t = 0; t < 8; t++) a[t] = _mm256_load_ps(p->b0 + 8 * t);
  for (int t = 0; t < m; t++) {
    __m256 xi = _mm256_set1_ps(nx[t]);
    const float *row = p->w0 + ni[t] * 64;
    for (int u = 0; u < 8; u++) a[u] = _mm256_fmadd_ps(xi, _mm256_load_ps(row + 8 * u), a[u]);
  }
  float h[64] __attribute__((aligned(32)));
  const __m256 zero = _mm256_setzero_ps();
  for (int t = 0; t < 8; t++) _mm256_store_ps(h + 8 * t, _mm256_max_ps(a[t], zero));
  __m256 u0 = _mm256_load_ps(p->b1), u1 = _mm256_load_ps(p->b1 + 8), u2 = _mm256_load_ps(p->b1 + 16),
         u3 = _mm256_load_ps(p->b1 + 24);
  __m256 v0 = zero, v1 = zero, v2 = zero, v3 = zero;
  for (int i = 0; i < 64; i += 2) {
    __m256 ha = _mm256_set1_ps(h[i]), hb = _mm256_set1_ps(h[i + 1]);
    const float *ra = p->w1 + i * 32, *rb = ra + 32;
    u0 = _mm256_fmadd_ps(ha, _mm256_load_ps(ra), u0);
    u1 = _mm256_fmadd_ps(ha, _mm256_load_ps(ra + 8), u1);
    u2 = _mm256_fmadd_ps(ha, _mm256_load_ps(ra + 16), u2);
    u3 = _mm256_fmadd_ps(ha, _mm256_load_ps(ra + 24), u3);
    v0 = _mm256_fmadd_ps(hb, _mm256_load_ps(rb), v0);
    v1 = _mm256_fmadd_ps(hb, _mm256_load_ps(rb + 8), v1);
    v2 = _mm256_fmadd_ps(hb, _mm256_load_ps(rb + 16), v2);
    v3 = _mm256_fmadd_ps(hb, _mm256_load_ps(rb + 24), v3);
  }
  float g[32] __attribute__((aligned(32)));
  _mm256_store_ps(g, _mm256_max_ps(_mm256_add_ps(u0, v0), zero));
  _mm256_store_ps(g + 8, _mm256_max_ps(_mm256_add_ps(u1, v1), zero));
  _mm256_store_ps(g + 16, _mm256_max_ps(_mm256_add_ps(u2, v2), zero));
  _mm256_store_ps(g + 24, _mm256_max_ps(_mm256_add_ps(u3, v3), zero));
  __m256 o[4] = {_mm256_load_ps(p->b2p), zero, zero, zero};
  for (int i = 0; i < 32; i += 4)
    for (int t = 0; t < 4; t++)
      o[t] = _mm256_fmadd_ps(_mm256_set1_ps(g[i + t]), _mm256_load_ps(p->w2p + (i + t) * 8), o[t]);
  float z[8] __attribute__((aligned(32)));
  _mm256_store_ps(z, _mm256_add_ps(_mm256_add_ps(o[0], o[1]), _mm256_add_ps(o[2], o[3])));
  int best = 0;
  for (int j = 1; j < p->c; j++) if (z[j] > z[best]) best = j;
  return best;
}

/* ---- Decision Tree, depth-3 blocks: 7 node tests per step with one gather + one compare. ---- */
typedef struct {
  const int32_t *feat;   /* [blocks][8] feature per lane (lane 7 unused) */
  const float *thr;      /* [blocks][8] float threshold rounded down so (float x <= thr) matches the double test */
  const int32_t *desc;   /* [blocks][8] next block id, or -(class+1) for a leaf */
  const uint8_t *lut;    /* [128] compare mask -> which of the 8 block exits */
} DTP;

int dt_simd(const DTP *p, const float *x, double r) {
  (void)r;
  int b = 0;
  for (;;) {
    __m256i fi = _mm256_load_si256((const __m256i *)(p->feat + b * 8));
    __m256 xv = _mm256_i32gather_ps(x, fi, 4);
    int m = _mm256_movemask_ps(_mm256_cmp_ps(xv, _mm256_load_ps(p->thr + b * 8), _CMP_LE_OQ));
    int nxt = p->desc[b * 8 + p->lut[m & 127]];
    if (nxt < 0) return -nxt - 1;
    b = nxt;
  }
}
