// Negacyclic Cooley-Tukey / Gentleman-Sande butterflies on [prime][coeff]
// Montgomery storage, using the same bit-reversed twiddle tables as CUDA.
// The lowering defines ren_coeff_t, REN_N, REN_NUM_PRIMES and modular helpers.

void ren_ntt(const ren_coeff_t *restrict src, ren_coeff_t *restrict dst,
             const ren_coeff_t *primes, const ren_coeff_t *p_inv,
             const ren_coeff_t *psis) {
  for (unsigned long long prime = 0; prime < REN_NUM_PRIMES; ++prime) {
    const ren_coeff_t p = primes[prime], pinv = p_inv[prime];
    ren_coeff_t *a = dst + prime * REN_N;
    for (unsigned long long i = 0; i < REN_N; ++i)
      a[i] = src[prime * REN_N + i] % p;
    for (unsigned long long m = 1, t = REN_N / 2; m < REN_N; m *= 2, t /= 2) {
      for (unsigned long long i = 0; i < m; ++i) {
        const ren_coeff_t w = psis[prime * REN_N + m + i];
        ren_coeff_t *u = a + 2 * t * i;
        for (unsigned long long k = 0; k < t; ++k) {
          const ren_coeff_t x = u[k];
          const ren_coeff_t y = ren_mont_mul(u[t + k], w, p, pinv);
          u[k] = ren_mod_add(x, y, p);
          u[t + k] = ren_mod_sub(x, y, p);
        }
      }
    }
  }
}

void ren_intt(const ren_coeff_t *restrict src, ren_coeff_t *restrict dst,
              const ren_coeff_t *primes, const ren_coeff_t *p_inv,
              const ren_coeff_t *psis_inv, const ren_coeff_t *n_inv) {
  for (unsigned long long prime = 0; prime < REN_NUM_PRIMES; ++prime) {
    const ren_coeff_t p = primes[prime], pinv = p_inv[prime];
    ren_coeff_t *a = dst + prime * REN_N;
    for (unsigned long long i = 0; i < REN_N; ++i)
      a[i] = src[prime * REN_N + i] % p;
    for (unsigned long long m = REN_N / 2, t = 1; m; m /= 2, t *= 2) {
      for (unsigned long long i = 0; i < m; ++i) {
        const ren_coeff_t w = psis_inv[prime * REN_N + m + i];
        ren_coeff_t *u = a + 2 * t * i;
        for (unsigned long long k = 0; k < t; ++k) {
          const ren_coeff_t x = u[k], y = u[t + k];
          u[k] = ren_mod_add(x, y, p);
          u[t + k] = ren_mont_mul(ren_mod_sub(x, y, p), w, p, pinv);
        }
      }
    }
    for (unsigned long long i = 0; i < REN_N; ++i)
      a[i] = ren_mont_mul(a[i], n_inv[prime], p, pinv);
  }
}
