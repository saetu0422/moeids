#include <stddef.h>
#include <stdint.h>
#include <x86intrin.h>

typedef int (*Fn)(const void *, const float *, double);

uint64_t tsc_now(void) { unsigned a; return __rdtscp(&a); }

/* Times every method on every input inside C, so no interpreter work sits between calls. */
void bench(int m, void **fns, void **packs, const float *X, int nf, const double *rate,
           const int32_t *idx, int nt, const int32_t *perm, uint64_t *cyc, int32_t *pred) {
  for (int t = 0; t < nt; t++) {
    const float *x = X + (size_t)idx[t] * nf;
    double r = rate[idx[t]];
    for (int q = 0; q < m; q++) {
      int j = perm[t * m + q];
      Fn f = (Fn)fns[j];
      _mm_lfence();
      uint64_t t0 = __rdtsc();
      _mm_lfence();
      int y = f(packs[j], x, r);
      unsigned aux;
      uint64_t t1 = __rdtscp(&aux);
      _mm_lfence();
      cyc[(size_t)t * m + j] = t1 - t0;
      pred[(size_t)t * m + j] = y;
    }
  }
}

int null_call(const void *p, const float *x, double r) { (void)p; (void)x; (void)r; return 0; }
