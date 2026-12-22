// Negacyclic Cooley-Tukey / Gentleman-Sande butterflies on [prime][coeff]
// Montgomery storage, using the same bit-reversed twiddle tables as CUDA.
// The lowering defines coeff_t, REN_N, REN_NUM_PRIMES and modular helpers.

REN_KERNEL void REN_NAME(ntt)(const coeff_t *restrict src,
                              coeff_t *restrict dst, const coeff_t *primes,
                              const coeff_t *p_inv, const coeff_t *psis) {
  for (unsigned long long prime = 0; prime < REN_NUM_PRIMES; ++prime) {
    const coeff_t p = primes[prime], pinv = p_inv[prime];
    coeff_t *a = dst + prime * REN_N;
    for (unsigned long long i = 0; i < REN_N; ++i)
      a[i] = src[prime * REN_N + i] % p;
    for (unsigned long long m = 1, t = REN_N / 2; m < REN_N; m *= 2, t /= 2) {
      for (unsigned long long i = 0; i < m; ++i) {
        const coeff_t w = psis[prime * REN_N + m + i];
        coeff_t *u = a + 2 * t * i;
        for (unsigned long long k = 0; k < t; ++k) {
          const coeff_t x = u[k];
          const coeff_t y = mont_mul(u[t + k], w, p, pinv);
          u[k] = mod_add(x, y, p);
          u[t + k] = mod_sub(x, y, p);
        }
      }
    }
  }
}

REN_KERNEL void REN_NAME(intt)(const coeff_t *restrict src,
                               coeff_t *restrict dst, const coeff_t *primes,
                               const coeff_t *p_inv, const coeff_t *psis_inv,
                               const coeff_t *n_inv) {
  for (unsigned long long prime = 0; prime < REN_NUM_PRIMES; ++prime) {
    const coeff_t p = primes[prime], pinv = p_inv[prime];
    coeff_t *a = dst + prime * REN_N;
    for (unsigned long long i = 0; i < REN_N; ++i)
      a[i] = src[prime * REN_N + i] % p;
    for (unsigned long long m = REN_N / 2, t = 1; m; m /= 2, t *= 2) {
      for (unsigned long long i = 0; i < m; ++i) {
        const coeff_t w = psis_inv[prime * REN_N + m + i];
        coeff_t *u = a + 2 * t * i;
        for (unsigned long long k = 0; k < t; ++k) {
          const coeff_t x = u[k], y = u[t + k];
          u[k] = mod_add(x, y, p);
          u[t + k] = mont_mul(mod_sub(x, y, p), w, p, pinv);
        }
      }
    }
    for (unsigned long long i = 0; i < REN_N; ++i)
      a[i] = mont_mul(a[i], n_inv[prime], p, pinv);
  }
}
