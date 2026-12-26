#define _GNU_SOURCE
#include "bmm.h"
#include <stdlib.h>

enum { MR = 16, NR = 32, KR = 8, MIN_DIM = 256, ALIGN = 128 };

extern void bmm_ime_pack_a(_Float16 *dst, const _Float16 *src, size_t stride,
                           size_t groups);
extern void bmm_ime_pack_b(_Float16 *dst, const _Float16 *src, size_t stride,
                           size_t groups);
extern void bmm_ime_tile(const _Float16 *a, const _Float16 *b, _Float16 *c,
                         size_t stride, size_t groups);

__attribute__((visibility("default"))) int
flaggems_k3_bmm_ime_v1(const _Float16 *a, const _Float16 *b, _Float16 *c,
                       int batch, int m, int n, int k) {
  int status = bmm_validate(a, b, c, batch, m, n, k);
  if (status)
    return status;
  if (m < MIN_DIM || n < MIN_DIM || k < MIN_DIM || m % MR || n % NR || k % KR ||
      (uintptr_t)a % 8 || (uintptr_t)c % 8)
    return EINVAL;

  const size_t bm = m, bn = n, bk = k, batches = batch;
  const size_t mt = bm / MR, nt = bn / NR, kg = bk / KR;
  const size_t as = MR * bk, bs = NR * bk;
  const size_t ap = batches * bm * bk, bp = batches * bn * bk;
  if (bp > PTRDIFF_MAX / sizeof(*a) - ap)
    return EOVERFLOW;

  _Float16 *pa = NULL;
  // A is [panel][k/8][row][k%8]; B is [panel][k/8][col][k%8].
#pragma omp parallel num_threads(WORKERS)
  {
    if (!bmm_check_team(&status)) {
#pragma omp single
      pa = aligned_alloc(ALIGN, (ap + bp) * sizeof(*pa));
      if (pa) {
        _Float16 *pb = pa + ap;
#pragma omp for schedule(static) nowait
        for (size_t p = 0; p < batches * mt; ++p) {
          const size_t row = (p % mt) * MR;
          const _Float16 *src = a + (p / mt * bm + row) * bk;
          bmm_ime_pack_a(pa + p * as, src, bk * sizeof(*a), kg);
        }

#pragma omp for schedule(static)
        for (size_t p = 0; p < batches * nt; ++p) {
          const size_t col = (p % nt) * NR;
          const _Float16 *src = b + p / nt * bk * bn + col;
          bmm_ime_pack_b(pb + p * bs, src, bn * sizeof(*b), kg);
        }

#pragma omp for schedule(static) nowait
        for (size_t p = 0; p < batches * mt; ++p) {
          const size_t batch_id = p / mt, row = (p % mt) * MR;
          for (size_t j = 0; j < nt; ++j) {
            _Float16 *out = c + (batch_id * bm + row) * bn + j * NR;
            const _Float16 *lhs = pa + p * as;
            const _Float16 *rhs = pb + (batch_id * nt + j) * bs;
            bmm_ime_tile(lhs, rhs, out, bn * sizeof(*out), kg);
          }
        }
      }
    }
  }
  if (status)
    return status;
  if (!pa)
    return ENOMEM;
  free(pa);
  return 0;
}
