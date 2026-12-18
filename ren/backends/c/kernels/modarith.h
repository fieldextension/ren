#ifndef REN_MODARITH_H
#define REN_MODARITH_H

// Same-modulus arithmetic on canonical residues in [0, p).
// Layout convention: [prime][coeff] = [p0[0..n-1], p1[0..n-1], ...]

static inline unsigned int ren_mod_add_u32(unsigned int a, unsigned int b,
                                           unsigned int p) {
  unsigned int s = a + b;
  return (s >= p) ? (s - p) : s;
}

static inline unsigned long long ren_mod_add_u64(unsigned long long a,
                                                 unsigned long long b,
                                                 unsigned long long p) {
  unsigned long long s = a + b;
  return (s >= p) ? (s - p) : s;
}

static inline unsigned int ren_mod_sub_u32(unsigned int a, unsigned int b,
                                           unsigned int p) {
  return (a >= b) ? (a - b) : (a + p - b);
}

static inline unsigned long long ren_mod_sub_u64(unsigned long long a,
                                                 unsigned long long b,
                                                 unsigned long long p) {
  return (a >= b) ? (a - b) : (a + p - b);
}

// Montgomery multiply within a single modulus. The caller is responsible for
// choosing operand/table forms so the result stays in the intended domain.
static inline unsigned int ren_mont_mul_u32(unsigned int a, unsigned int b,
                                            unsigned int p,
                                            unsigned int p_inv) {
  unsigned long long z = (unsigned long long)a * (unsigned long long)b;
  unsigned int t = (unsigned int)z * p_inv;
  unsigned long long u = (unsigned long long)t * (unsigned long long)p;
  unsigned int r = (unsigned int)((z + u) >> 32);
  return (r >= p) ? (r - p) : r;
}

static inline unsigned long long ren_mont_mul_u64(unsigned long long a,
                                                  unsigned long long b,
                                                  unsigned long long p,
                                                  unsigned long long p_inv) {
  unsigned __int128 z = (unsigned __int128)a * (unsigned __int128)b;
  unsigned long long t = (unsigned long long)z * p_inv;
  unsigned __int128 u = (unsigned __int128)t * (unsigned __int128)p;
  unsigned long long r = (unsigned long long)((z + u) >> 64);
  return (r >= p) ? (r - p) : r;
}

#endif
