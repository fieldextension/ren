// Samplers on [prime][coeff] Montgomery storage. Coefficient idx reads block
// idx of the ChaCha20 stream. primes, p_inv and r2 are the ring's tables.
// The lowering defines coeff_t, REN_N, REN_NUM_PRIMES and modular helpers.

// The Montgomery residue of the signed integer v modulo p.
static inline coeff_t REN_NAME(random_encode)(long long v, coeff_t p,
                                              coeff_t p_inv, coeff_t r2) {
  return mont_mul((coeff_t)signed_mod(v, p), r2, p, p_inv);
}

// -1 and 1 with probability 1/4 each, 0 otherwise, from the low two bits of
// the first word of the block.
REN_KERNEL void REN_NAME(random_ternary)(coeff_t *restrict dst,
                                         const unsigned int *restrict key,
                                         const coeff_t *primes,
                                         const coeff_t *p_inv,
                                         const coeff_t *r2,
                                         unsigned long long stream_id) {
  for (unsigned long long idx = 0; idx < REN_N; ++idx) {
    unsigned int w[16];
    chacha_block(w, key, stream_id, idx);
    const long long v = ternary(w[0]);
    for (unsigned long long i = 0; i < REN_NUM_PRIMES; ++i)
      dst[i * REN_N + idx] =
          REN_NAME(random_encode)(v, primes[i], p_inv[i], r2[i]);
  }
}

// Exactly h coefficients of +-1, the rest 0. Words from blocks 0, 1, ... pick
// location word & (n - 1), skipping taken ones, with sign -1 iff the top bit
// is set.
REN_KERNEL void REN_NAME(random_sparse_ternary)(
    coeff_t *restrict dst, const unsigned int *restrict key,
    const coeff_t *primes, const coeff_t *p_inv, const coeff_t *r2,
    unsigned long long stream_id, unsigned long long h) {
  for (unsigned long long i = 0; i < REN_NUM_PRIMES * REN_N; ++i)
    dst[i] = 0;
  unsigned long long found = 0;
  for (unsigned long long block = 0; found < h; ++block) {
    unsigned int w[16];
    chacha_block(w, key, stream_id, block);
    for (int k = 0; k < 16 && found < h; ++k) {
      const unsigned long long loc = w[k] & (REN_N - 1);
      // Taken locations hold the nonzero Montgomery residue of +-1.
      if (dst[loc] != 0)
        continue;
      const long long v = sparse_sign(w[k]);
      for (unsigned long long i = 0; i < REN_NUM_PRIMES; ++i)
        dst[i * REN_N + loc] =
            REN_NAME(random_encode)(v, primes[i], p_inv[i], r2[i]);
      ++found;
    }
  }
}

// Uniform in [-bound, bound]: u uniform in [0, 2 bound], retried every n
// blocks, then u - bound. The lowering checks 2 bound + 1 < 2^64.
REN_KERNEL void REN_NAME(random_uniform_bounded)(
    coeff_t *restrict dst, const unsigned int *restrict key,
    const coeff_t *primes, const coeff_t *p_inv, const coeff_t *r2,
    unsigned long long stream_id, unsigned long long bound) {
  for (unsigned long long idx = 0; idx < REN_N; ++idx) {
    const unsigned long long u =
        uniform(key, stream_id, idx, REN_N, 2 * bound + 1);
    const long long v =
        u >= bound ? (long long)(u - bound) : -(long long)(bound - u);
    for (unsigned long long i = 0; i < REN_NUM_PRIMES; ++i)
      dst[i * REN_N + idx] =
          REN_NAME(random_encode)(v, primes[i], p_inv[i], r2[i]);
  }
}

// Residues uniform modulo each prime, stored as drawn since a uniform residue
// is also uniform in Montgomery form. Element g comes from block g, retried
// every n * REN_NUM_PRIMES blocks.
REN_KERNEL void REN_NAME(random_uniform_mod_q)(coeff_t *restrict dst,
                                               const unsigned int *restrict key,
                                               const coeff_t *primes,
                                               unsigned long long stream_id) {
  for (unsigned long long g = 0; g < REN_NUM_PRIMES * REN_N; ++g)
    dst[g] = (coeff_t)uniform(key, stream_id, g, REN_N * REN_NUM_PRIMES,
                              primes[g / REN_N]);
}
