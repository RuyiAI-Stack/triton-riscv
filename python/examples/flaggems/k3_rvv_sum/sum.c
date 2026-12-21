#define _GNU_SOURCE
#include <errno.h>
#include <omp.h>
#include <sched.h>
#include <stddef.h>
#include <stdint.h>

enum { WORKERS = 8, BLOCK = 256, MIN_LENGTH = 65536 };

extern float flaggems_k3_rvv_sum_blocks(const float *input, size_t blocks);

static int on_a100(void) {
  const int cpu = sched_getcpu();
  if (cpu < 8 || cpu >= 16)
    return 0;
  cpu_set_t allowed;
  if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0 ||
      CPU_COUNT(&allowed) == 0)
    return 0;
#pragma clang loop vectorize(disable)
  for (int c = 0; c < CPU_SETSIZE; ++c)
    if (CPU_ISSET(c, &allowed) && (c < 8 || c >= 16))
      return 0;

  size_t vlenb;
  __asm__ volatile("csrr %0, vlenb" : "=r"(vlenb));
  return vlenb == 128;
}

__attribute__((visibility("default"))) int
flaggems_k3_rvv_sum_v1(const float *input, float *out, size_t n) {
  if (!input || !out || n < MIN_LENGTH || n > SIZE_MAX / sizeof(*input) ||
      (uintptr_t)input % _Alignof(float) || (uintptr_t)out % _Alignof(float))
    return EINVAL;

  const size_t blocks = n / BLOCK;
  const size_t base = blocks / WORKERS;
  const size_t extra = blocks % WORKERS;
  float partials[WORKERS];
  int status = 0;
#pragma omp parallel num_threads(WORKERS) reduction(| : status)
  {
    if (omp_get_num_threads() != WORKERS || !on_a100()) {
      status = ENOTSUP;
    } else {
      const size_t id = (size_t)omp_get_thread_num();
      const size_t start = id * base + (id < extra ? id : extra);
      const size_t count = base + (id < extra);
      partials[id] = flaggems_k3_rvv_sum_blocks(input + start * BLOCK, count);
    }
  }
  if (status)
    return status;

  // Join all workers and consume the scalar tail before writing to out.
  float total = 0.0f;
  for (int i = 0; i < WORKERS; ++i)
    total += partials[i];
#pragma clang loop vectorize(disable)
  for (size_t i = blocks * BLOCK; i < n; ++i)
    total += input[i];
  *out = total;
  return 0;
}
