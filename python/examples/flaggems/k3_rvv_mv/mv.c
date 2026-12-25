#define _GNU_SOURCE
#include <errno.h>
#include <omp.h>
#include <sched.h>
#include <stddef.h>
#include <stdint.h>

enum { WORKERS = 8, A100_FIRST_CPU = 8, A100_END_CPU = 16 };
enum { ROW_BLOCK = 16, LANES = 128, MR = 4 };

__attribute__((visibility("hidden"))) void
mv_rvv_rows(const _Float16 *matrix, const _Float16 *vec, _Float16 *out,
            size_t cols, size_t rows);

static int on_a100(void) {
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

__attribute__((visibility("default"))) int
flaggems_k3_mv_rvv_v1(const _Float16 *matrix, const _Float16 *vec,
                      _Float16 *out, int rows, int cols) {
  if (!matrix || !vec || !out || rows < WORKERS * ROW_BLOCK || cols < LANES ||
      rows % ROW_BLOCK || cols % LANES || (int64_t)rows * cols > INT32_MAX ||
      (uintptr_t)matrix % 2 || (uintptr_t)vec % 2 || (uintptr_t)out % 2)
    return EINVAL;

  const size_t matrix_bytes = (size_t)rows * cols * sizeof(*matrix);
  const size_t vec_bytes = cols * sizeof(*vec), out_bytes = rows * sizeof(*out);
  const uintptr_t a = (uintptr_t)matrix, b = (uintptr_t)vec, c = (uintptr_t)out;
  if (matrix_bytes > UINTPTR_MAX - a || vec_bytes > UINTPTR_MAX - b ||
      out_bytes > UINTPTR_MAX - c)
    return EINVAL;
  if ((c < a + matrix_bytes && a < c + out_bytes) ||
      (c < b + vec_bytes && b < c + out_bytes))
    return EINVAL;

  const size_t groups = rows / MR;
  const size_t base = groups / WORKERS, extra = groups % WORKERS;
  int status = 0;
#pragma omp parallel num_threads(WORKERS)
  {
    if (omp_get_num_threads() != WORKERS || !on_a100()) {
#pragma omp atomic write
      status = ENOTSUP;
    }
#pragma omp barrier
    if (!status) {
      const size_t id = omp_get_thread_num();
      const size_t start = MR * (id * base + (id < extra ? id : extra));
      const size_t count = MR * (base + (id < extra));
      mv_rvv_rows(matrix + start * cols, vec, out + start, cols, count);
    }
  }
  return status;
}
