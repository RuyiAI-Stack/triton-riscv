#define _GNU_SOURCE
#include "bmm.h"
#include <riscv_vector.h>

enum { WIDE_ROWS = 6, NARROW_ROWS = 4, WIDE_N = 128 };

struct tile {
  const _Float16 *a;
  const _Float16 *b;
  _Float16 *c;
  size_t n;
  size_t k;
};

#define ROWS_1(X) X(0)
#define ROWS_2(X) ROWS_1(X) X(1)
#define ROWS_4(X) ROWS_2(X) X(2) X(3)
#define ROWS_6(X) ROWS_4(X) X(4) X(5)

#define INIT(r)                                                                \
  vfloat32m4_t acc##r = __riscv_vfwmul_vf_f32m4(first, t.a[(r) * t.k], vl);
#define MAC(r)                                                                 \
  acc##r = __riscv_vfwmacc_vf_f32m4(acc##r, t.a[(r) * t.k + p], rhs, vl);
#define STORE(r)                                                               \
  __riscv_vse16_v_f16m2(t.c + (r) * t.n + col,                                 \
                        __riscv_vfncvt_f_f_w_f16m2(acc##r, vl), vl);

// At VLEN=1024, e16,m2 covers 128 columns. Sharing one B load across six
// rows uses 24 vector registers for the e32,m4 accumulators.
#define DEFINE_KERNEL(count)                                                   \
  static inline                                                                \
      __attribute__((always_inline)) void kernel_##count(struct tile t) {      \
    for (size_t col = 0; col < t.n;) {                                         \
      const size_t vl = __riscv_vsetvl_e16m2(t.n - col);                       \
      const _Float16 *bp = t.b + col;                                          \
      const vfloat16m2_t first = __riscv_vle16_v_f16m2(bp, vl);                \
      ROWS_##count(INIT) for (size_t p = 1; p < t.k; ++p) {                    \
        bp += t.n;                                                             \
        const vfloat16m2_t rhs = __riscv_vle16_v_f16m2(bp, vl);                \
        ROWS_##count(MAC)                                                      \
      }                                                                        \
      ROWS_##count(STORE) col += vl;                                           \
    }                                                                          \
  }

DEFINE_KERNEL(6)
DEFINE_KERNEL(4)
DEFINE_KERNEL(2)
DEFINE_KERNEL(1)

__attribute__((visibility("default"))) int
flaggems_k3_bmm_rvv_v1(const _Float16 *a, const _Float16 *b, _Float16 *c,
                       int batch, int m, int n, int k) {
  int status = bmm_validate(a, b, c, batch, m, n, k);
  if (status)
    return status;

  const size_t a_stride = (size_t)m * k;
  const size_t b_stride = (size_t)k * n;
  const size_t c_stride = (size_t)m * n;
  const size_t rows = n > WIDE_N ? WIDE_ROWS : NARROW_ROWS;
  const size_t tiles_per_batch = ((size_t)m + rows - 1) / rows;
  const size_t tiles = (size_t)batch * tiles_per_batch;
#pragma omp parallel num_threads(WORKERS)
  {
    if (!bmm_check_team(&status)) {
#pragma omp for schedule(static) nowait
      for (size_t i = 0; i < tiles; ++i) {
        const size_t bi = i / tiles_per_batch;
        const size_t row = (i % tiles_per_batch) * rows;
        struct tile t = {a + bi * a_stride + row * k, b + bi * b_stride,
                         c + bi * c_stride + row * n, (size_t)n, (size_t)k};
        size_t left = (size_t)m - row;
        if (rows == WIDE_ROWS && left >= WIDE_ROWS) {
          kernel_6(t);
        } else if (left >= NARROW_ROWS) {
          kernel_4(t);
          if (rows == NARROW_ROWS || left == NARROW_ROWS)
            continue;
          t.a += NARROW_ROWS * t.k;
          t.c += NARROW_ROWS * t.n;
          kernel_1(t);
        } else {
          if (left >= 2) {
            kernel_2(t);
            t.a += 2 * t.k;
            t.c += 2 * t.n;
            left -= 2;
          }
          if (left != 0)
            kernel_1(t);
        }
      }
    }
  }
  return status;
}
