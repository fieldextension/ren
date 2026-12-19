#include "ckks.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr)                                                            \
  do {                                                                         \
    if ((expr) != 0)                                                           \
      return __LINE__;                                                         \
  } while (0)
#define READ(x) CHECK(fread(&(x), sizeof(x), 1, stdin) != 1)
#define WRITE(x) CHECK(fwrite(&(x), sizeof(x), 1, stdout) != 1)

static ckks_secret_key sk;
static ckks_public_key pk;
static ckks_ciphertext ct;
static ckks_slot slots[CKKS_SLOTS];

#ifdef USE_CUDA
static ckks_evaluation_keys eval;

static int compare_batch(void *ctx, const void *data, size_t size) {
  size_t *offset = ctx;
  CHECK(size > sizeof(eval) - *offset);
  CHECK(memcmp((const unsigned char *)&eval + *offset, data, size));
  *offset += size;
  return 0;
}

#else
static int write_key(void *ctx, const void *data, size_t bytes) {
  return fwrite(data, 1, bytes, stdout) != bytes;
}

static int cancel(void *ctx, const void *data, size_t bytes) {
  ++*(int *)ctx;
  return 1;
}
#endif

int main(int argc, char **argv) {
  ckks_client *client;
  uint8_t seed[CKKS_SEED_BYTES];
  uint32_t count;

  READ(seed);
#ifdef USE_CUDA
  int device = atoi(argv[1]);
  CHECK(ckks_keygen(device, seed, &sk, &pk,
                    (ckks_key_output){&eval, sizeof(eval)}));
  static unsigned char buffer[CKKS_KEYGEN_BUFFER_BYTES];
  size_t offset = 0;
  CHECK(ckks_keygen(
      device, seed, &sk, &pk,
      (ckks_key_output){buffer, sizeof(buffer), compare_batch, &offset}));
  CHECK(offset != sizeof(eval));
  WRITE(eval);
  CHECK(ckks_client_create(device, &client));
#else
  int calls = 0;
  CHECK(ckks_keygen(seed, &sk, &pk, cancel, &calls) != -1 || calls != 1);
  CHECK(ckks_keygen(seed, &sk, &pk, write_key, NULL));
  CHECK(ckks_client_create(&client));
#endif
  WRITE(sk);
  WRITE(pk);
  READ(count);
  READ(slots);
  READ(seed);
  CHECK(ckks_encrypt(client, &pk, slots, count, seed, &ct));
  WRITE(ct);
  CHECK(ckks_decrypt(client, &sk, &ct, slots, CKKS_SLOTS));
  WRITE(slots);

  // Reuse the client with a different key and ciphertext from Python.
  READ(sk);
  READ(ct);
  CHECK(ckks_decrypt(client, &sk, &ct, slots, CKKS_SLOTS));
  WRITE(slots);
  ckks_client_destroy(client);
  return 0;
}
