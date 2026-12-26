#ifndef FLAGGEMS_K3_BMM_H
#define FLAGGEMS_K3_BMM_H

#include <errno.h>
#include <omp.h>
#include <sched.h>
#include <stddef.h>
#include <stdint.h>

enum { WORKERS = 8, A100_FIRST_CPU = 8, A100_END_CPU = 16 };

static inline int bmm_validate(const _Float16 *a, const _Float16 *b,
                               const _Float16 *c, int batch, int m, int n,
                               int k) {
  if (!a || !b || !c || batch <= 0 || m <= 0 || n <= 0 || k <= 0 ||
      (uintptr_t)a % _Alignof(_Float16) || (uintptr_t)b % _Alignof(_Float16) ||
      (uintptr_t)c % _Alignof(_Float16))
    return EINVAL;

  const size_t limit = PTRDIFF_MAX / sizeof(*a) / (size_t)batch;
  if ((size_t)m > limit / (size_t)k || (size_t)k > limit / (size_t)n ||
      (size_t)m > limit / (size_t)n)
    return EOVERFLOW;
  return 0;
}

static inline int bmm_on_a100(void) {
  const int cpu = sched_getcpu();
  if (cpu < A100_FIRST_CPU || cpu >= A100_END_CPU)
    return 0;

  cpu_set_t allowed;
  if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0 ||
      CPU_COUNT(&allowed) == 0)
    return 0;
#pragma clang loop vectorize(disable)
  for (int c = 0; c < CPU_SETSIZE; ++c)
    if (CPU_ISSET(c, &allowed) && (c < A100_FIRST_CPU || c >= A100_END_CPU))
      return 0;

  size_t vlenb;
  __asm__ volatile("csrr %0, vlenb" : "=r"(vlenb));
  return vlenb == 128;
}

// Every worker must call this before packing or computing in this team.
static inline int bmm_check_team(int *status) {
  if (omp_get_num_threads() != WORKERS || !bmm_on_a100()) {
#pragma omp atomic write
    *status = ENOTSUP;
  }
#pragma omp barrier
  return *status;
}

#endif
