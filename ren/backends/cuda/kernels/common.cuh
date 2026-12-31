#pragma once

#ifndef __CUDACC_RTC__
#include <cassert>
#endif

#include "montgomery.cuh"

// Shared modular arithmetic helpers for RNS-aware CUDA kernels.
// Layout convention: [prime][coeff] = [p0[0..n-1], p1[0..n-1], ...]

/**
 * @returns the bit width of `p`
 */
__device__ __host__ __forceinline__ unsigned int
ren_bit_width_u64(unsigned long long p) {
  if (p == 0)
    return 0;
#if defined(__CUDA_ARCH__)
  return 64U - (unsigned int)__clzll(p);
#else
  return 64U - (unsigned int)__builtin_clzll(p);
#endif
}

// Basic same-modulus arithmetic on already-reduced residues.
template <typename T>
__device__ __host__ __forceinline__ T ren_mod_add(T a, T b, T p) {
  T s = a + b;
  return (s >= p) ? (s - p) : s;
}

template <typename T>
__device__ __host__ __forceinline__ T ren_mod_sub(T a, T b, T p) {
  return (a >= b) ? (a - b) : (a + p - b);
}

template <typename T>
__device__ __host__ __forceinline__ T ren_mod_neg(T a, T p) {
  return (a == 0) ? 0 : (p - a);
}

// Reduce a in [0, factor*p) to [0, p). factor >= 1, p > 0, and factor*p
// must fit in T.
template <typename T>
__device__ __host__ __forceinline__ T ren_mod_reduce(T a, T p,
                                                     unsigned int factor = 2) {
#if DEBUG >= 1
  using Wide = typename RenWord<T>::wide_t;
  const Wide bound = (Wide)p * factor;
  assert(factor > 0 && p > 0 && bound < ((Wide)1 << RenWord<T>::bits) &&
         (Wide)a < bound);
#endif
  while (factor > 1) {
    factor -= factor / 2; // Halve the bound, rounding up.
    const T multiple = p * factor;
    a = a >= multiple ? a - multiple : a;
  }
  return a;
}

template <typename T>
__device__ __host__ __forceinline__ T ren_reduce(unsigned long long a, T p) {
  const unsigned long long p_wide = (unsigned long long)p;
  while (a >= p_wide)
    a -= p_wide;
  return (T)a;
}

// Montgomery multiply: a*b must be below p*R, with p < R/2. A word-sized
// operand and a canonical operand satisfy this bound. The lazy result is in
// [0, 2p). The caller chooses operand/table forms to preserve the intended domain.
template <typename T>
__device__ __host__ __forceinline__ T ren_mont_mul_lazy(T a, T b, T p,
                                                        T p_inv) {
  using Wide = typename RenWord<T>::wide_t;
  Wide z = (Wide)a * (Wide)b;
  T t = (T)z * p_inv;
  Wide u = (Wide)t * (Wide)p;
  T r = (T)((z + u) >> RenWord<T>::bits);
#if DEBUG >= 1
  assert(r < p + p);
#endif
  return r;
}

// Canonical Montgomery result in [0, p), sharing the lazy multiply body.
template <typename T>
__device__ __host__ __forceinline__ T ren_mont_mul(T a, T b, T p, T p_inv) {
  return ren_mod_reduce(ren_mont_mul_lazy(a, b, p, p_inv), p);
}
