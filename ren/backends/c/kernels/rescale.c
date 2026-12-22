// Rounded rescale of [prime][coeff] Montgomery storage from the source basis
// to a destination basis that drops the removed primes (product P) and may add
// primes absent from the source (product A, 1 for a quotient). Each
// coefficient c in [0, Q) becomes (c A - r) / P, where r is c A mod P centered
// to (-P/2, P/2). P is odd, so there are no ties. r comes from an exact CRT
// over the removed limbs.
// The lowering defines coeff_t, REN_N, REN_NUM_REMOVED, REN_NUM_PRIMES and
// modular helpers.

#define REN_ADDED 0xFFFFFFFFU

// c mod q from the mixed-radix digits v[0..k) of c over the basis b, by
// Horner's rule: c = v[0] + v[1] b[0] + v[2] b[0] b[1] + ...
static inline unsigned long long
REN_NAME(mixed_radix_mod)(const unsigned long long *v, const coeff_t *b,
                          unsigned long long k, unsigned long long q) {
  unsigned long long r = 0;
  for (unsigned long long i = k; i-- > 0;)
    r = (unsigned long long)(((unsigned __int128)r * b[i] + v[i]) % q);
  return r;
}

// Garner's algorithm, in place: on entry v[i] = c mod b[i], on return v holds
// the mixed-radix digits of c. crt_inv[i] = (b[0] ... b[i-1])^-1 mod b[i].
static inline void REN_NAME(garner)(unsigned long long *v, const coeff_t *b,
                                    const coeff_t *crt_inv,
                                    unsigned long long k) {
  for (unsigned long long i = 1; i < k; ++i) {
    const unsigned long long r = REN_NAME(mixed_radix_mod)(v, b, i, b[i]);
    const unsigned long long diff = mod_sub_u64(v[i], r, b[i]);
    v[i] = (unsigned long long)((unsigned __int128)diff * crt_inv[i] % b[i]);
  }
}

// c > floor(prod(b) / 2): for odd moduli floor(prod(b) / 2) has the digits
// (b[i] - 1) / 2, so compare digit-wise from the most significant one.
static inline int REN_NAME(mixed_radix_gt_half)(const unsigned long long *v,
                                                const coeff_t *b,
                                                unsigned long long k) {
  for (unsigned long long i = k; i-- > 0;) {
    const unsigned long long half = b[i] / 2;
    if (v[i] != half)
      return v[i] > half;
  }
  return 0;
}

// removed_primes, removed_p_inv and crt_inv are ring tables of the removed
// primes, and dst_primes, dst_p_inv and dst_r2 those of the destination.
// removed_src and dst_src hold the source limb of each removed and destination
// prime, with REN_ADDED for an added prime. removed_scale and dst_scale hold A,
// and p_inv_mod holds P^-1, in Montgomery form. prod_mod_r2 holds P R^2.
REN_KERNEL void
REN_NAME(rescale)(const coeff_t *restrict src, coeff_t *restrict dst,
                  const unsigned int *removed_src,
                  const coeff_t *removed_primes, const coeff_t *removed_p_inv,
                  const coeff_t *crt_inv, const coeff_t *removed_scale,
                  const coeff_t *dst_primes, const coeff_t *dst_p_inv,
                  const coeff_t *dst_r2, const unsigned int *dst_src,
                  const coeff_t *dst_scale, const coeff_t *prod_mod_r2,
                  const coeff_t *p_inv_mod) {
  for (unsigned long long idx = 0; idx < REN_N; ++idx) {
    // Mixed-radix digits of c A mod P, then whether it exceeds P/2.
    unsigned long long v[REN_NUM_REMOVED];
    for (unsigned long long i = 0; i < REN_NUM_REMOVED; ++i) {
      const coeff_t b = removed_primes[i], b_inv = removed_p_inv[i];
      const coeff_t scaled = mont_mul(src[removed_src[i] * REN_N + idx],
                                      removed_scale[i], b, b_inv);
      v[i] = mont_mul(scaled, 1, b, b_inv);
    }
    REN_NAME(garner)(v, removed_primes, crt_inv, REN_NUM_REMOVED);
    const int negative =
        REN_NAME(mixed_radix_gt_half)(v, removed_primes, REN_NUM_REMOVED);

    for (unsigned long long d = 0; d < REN_NUM_PRIMES; ++d) {
      const coeff_t q = dst_primes[d], q_inv = dst_p_inv[d];
      // c A mod q: zero when q is an added prime, which divides A.
      coeff_t scaled = 0;
      if (dst_src[d] != REN_ADDED)
        scaled =
            mont_mul(src[dst_src[d] * REN_N + idx], dst_scale[d], q, q_inv);
      const coeff_t r = (coeff_t)REN_NAME(mixed_radix_mod)(v, removed_primes,
                                                           REN_NUM_REMOVED, q);
      const coeff_t centered =
          mod_sub(mont_mul(r, dst_r2[d], q, q_inv),
                  mont_mul(negative, prod_mod_r2[d], q, q_inv), q);
      dst[d * REN_N + idx] =
          mont_mul(mod_sub(scaled, centered, q), p_inv_mod[d], q, q_inv);
    }
  }
}

#undef REN_ADDED
