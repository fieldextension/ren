#ifndef REN_RANDOM_H
#define REN_RANDOM_H

// ChaCha20 based on D. J. Bernstein's public-domain reference implementation.
// Block b of stream s is the RFC 8439
// block with 32-bit counter b and nonce (s low, s high, 0), matching the python
// backend's cryptography ChaCha20 stream.
static inline unsigned int ren_rotl32(unsigned int v, unsigned int c) {
  return (v << c) | (v >> (32 - c));
}

#define REN_QUARTERROUND(a, b, c, d)                                           \
  x[a] += x[b];                                                                \
  x[d] = ren_rotl32(x[d] ^ x[a], 16);                                          \
  x[c] += x[d];                                                                \
  x[b] = ren_rotl32(x[b] ^ x[c], 12);                                          \
  x[a] += x[b];                                                                \
  x[d] = ren_rotl32(x[d] ^ x[a], 8);                                           \
  x[c] += x[d];                                                                \
  x[b] = ren_rotl32(x[b] ^ x[c], 7);

static inline void ren_chacha20(unsigned int x[16], const unsigned int *key,
                                unsigned long long stream_id,
                                unsigned int block) {
  x[0] = 0x61707865U;
  x[1] = 0x3320646eU;
  x[2] = 0x79622d32U;
  x[3] = 0x6b206574U;
  for (int i = 0; i < 8; ++i) {
    x[i + 4] = key[i];
  }
  x[12] = block;
  x[13] = (unsigned int)stream_id;
  x[14] = (unsigned int)(stream_id >> 32);
  x[15] = 0;
  for (int i = 0; i < 10; ++i) {
    REN_QUARTERROUND(0, 4, 8, 12)
    REN_QUARTERROUND(1, 5, 9, 13)
    REN_QUARTERROUND(2, 6, 10, 14)
    REN_QUARTERROUND(3, 7, 11, 15)
    REN_QUARTERROUND(0, 5, 10, 15)
    REN_QUARTERROUND(1, 6, 11, 12)
    REN_QUARTERROUND(2, 7, 8, 13)
    REN_QUARTERROUND(3, 4, 9, 14)
  }
  x[0] += 0x61707865U;
  x[1] += 0x3320646eU;
  x[2] += 0x79622d32U;
  x[3] += 0x6b206574U;
  for (int i = 0; i < 8; ++i)
    x[i + 4] += key[i];
  x[12] += block;
  x[13] += (unsigned int)stream_id;
  x[14] += (unsigned int)(stream_id >> 32);
}

#undef REN_QUARTERROUND

// Bit-to-sample mappings shared by the ChaCha stream consumers.
static inline int ren_ternary(unsigned int word) {
  return (int)(word & 1) - (int)((word >> 1) & 1);
}

static inline int ren_sparse_sign(unsigned int word) {
  return 1 - 2 * (int)(word >> 31);
}

// Accept a uniform residue only from a complete bucket of [0, 2^128).
// The caller owns stream advancement.
static inline int ren_uniform_accept(const unsigned int words[4],
                                     unsigned long long modulus,
                                     unsigned long long *out) {
  const unsigned __int128 value =
      (unsigned __int128)words[0] | (unsigned __int128)words[1] << 32 |
      (unsigned __int128)words[2] << 64 | (unsigned __int128)words[3] << 96;
  *out = (unsigned long long)(value % modulus);
  return value - *out <= (unsigned __int128)0 - modulus;
}

// The residue of the signed integer v in [0, p).
static inline unsigned long long ren_signed_mod(long long v,
                                                unsigned long long p) {
  const unsigned long long r =
      (v < 0 ? 0ULL - (unsigned long long)v : (unsigned long long)v) % p;
  return (v < 0 && r != 0) ? p - r : r;
}

// Block `block` of the stream. The lowering bounds the blocks a draw needs, so
// only an unlucky run of rejections can reach the end of the stream.
static inline void ren_chacha_block(unsigned int out[16],
                                    const unsigned int *key,
                                    unsigned long long stream_id,
                                    unsigned long long block) {
  if (block >= (1ULL << 32))
    __builtin_trap();
  ren_chacha20(out, key, stream_id, (unsigned int)block);
}

// A uniform value in [0, modulus): the first 128 bits of block `block`
// (little-endian) reduced mod modulus, retried `stride` blocks ahead while
// they fall in the incomplete top bucket of [0, 2^128).
static inline unsigned long long ren_uniform(const unsigned int *key,
                                             unsigned long long stream_id,
                                             unsigned long long block,
                                             unsigned long long stride,
                                             unsigned long long modulus) {
  for (;; block += stride) {
    unsigned int w[16];
    unsigned long long out;
    ren_chacha_block(w, key, stream_id, block);
    if (ren_uniform_accept(w, modulus, &out))
      return out;
  }
}

#endif
