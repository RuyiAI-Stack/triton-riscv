#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <sched.h>
#include <stddef.h>
#include <string.h>

enum { HEADS = 8, WIDTH = 128, TILE = 8, MAX_LENGTH = 4096 };

// The assembly leaf accepts only complete eight-token tiles.
extern void flaggems_k3_qk(const _Float16 *q, const _Float16 *k, float *scores,
                           size_t tiles);

static int on_a100(void) {
  cpu_set_t allowed;
  if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0 ||
      CPU_COUNT(&allowed) == 0)
    return 0;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
    if (CPU_ISSET(cpu, &allowed) && (cpu < 8 || cpu >= 16))
      return 0;
  size_t vlenb;
  __asm__ volatile("csrr %0, vlenb" : "=r"(vlenb));
  return vlenb == 128;
}

// Keep vector work out of the worker until its A100 affinity is checked.
__attribute__((noinline)) static void
decode_head(const _Float16 *q, const _Float16 *k, const _Float16 *v,
            _Float16 *out, float *log2_lse, size_t length) {
  const size_t full_tiles = length / TILE;
  const size_t tail = length % TILE;
  _Alignas(8) float scores[MAX_LENGTH];
  if (full_tiles)
    flaggems_k3_qk(q, k, scores, full_tiles);
  if (tail) {
    _Alignas(8) _Float16 keys[TILE * WIDTH] = {0};
    memcpy(keys, k + full_tiles * TILE * WIDTH, tail * WIDTH * sizeof(*k));
    flaggems_k3_qk(q, keys, scores + full_tiles * TILE, 1);
  }

  const float scale = 0.08838834764831845f; // 1/sqrt(128)
  float maximum = -INFINITY;
  for (size_t n = 0; n < length; ++n) {
    scores[n] *= scale;
    maximum = fmaxf(maximum, scores[n]);
  }

  float denominator = 0.0f;
  float acc[WIDTH] = {0};
  // Padded scores never contribute. Keep weights and PV in FP32.
  for (size_t n = 0; n < length; ++n) {
    const float weight = expf(scores[n] - maximum);
    denominator += weight;
    for (size_t d = 0; d < WIDTH; ++d)
      acc[d] += weight * (float)v[n * WIDTH + d];
  }
  for (size_t d = 0; d < WIDTH; ++d)
    out[d] = (_Float16)(acc[d] / denominator);
  *log2_lse = maximum * 1.4426950408889634f + log2f(denominator);
}

__attribute__((visibility("default"))) int
flaggems_k3_packed_decode_v1(const _Float16 *q, const _Float16 *k,
                             const _Float16 *v, _Float16 *out, float *log2_lse,
                             size_t length) {
  if (length == 0 || length > MAX_LENGTH)
    return EINVAL;

  int status = 0;
  // Each head owns its scratch buffers and output. The implicit join makes the
  // call synchronous even when OpenMP supplies fewer than eight workers.
#pragma omp parallel num_threads(HEADS) reduction(| : status)
  {
    const int ready = on_a100();
#pragma omp for schedule(static, 1)
    for (int h = 0; h < HEADS; ++h) {
      if (ready)
        decode_head(q + h * WIDTH, k + h * length * WIDTH,
                    v + h * length * WIDTH, out + h * WIDTH, log2_lse + h,
                    length);
      else
        status = ENOTSUP;
    }
  }
  return status;
}
