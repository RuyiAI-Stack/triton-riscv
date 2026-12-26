#define _GNU_SOURCE
#include <errno.h>
#include <omp.h>
#include <sched.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

enum { MR = 16, NR = 32, KR = 8, MIN_DIM = 256, ALIGN = 128 };
enum { WORKERS = 8, A100_FIRST_CPU = 8, A100_END_CPU = 16 };

extern void addmm_ime_pack_a(_Float16 *dst, const _Float16 *src, size_t stride,
                             size_t groups);
extern void addmm_ime_pack_b(_Float16 *dst, const _Float16 *src, size_t stride,
                             size_t groups);
extern void addmm_ime_tile(const _Float16 *a, const _Float16 *b, _Float16 *out,
                           size_t stride, size_t groups, const _Float16 *bias);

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
flaggems_k3_addmm_ime_v1(const _Float16 *a, const _Float16 *b,
                         const _Float16 *bias, _Float16 *out, int m, int n,
                         int k) {
  if (!a || !b || !bias || !out || m < MIN_DIM || n < MIN_DIM || k < MIN_DIM ||
      m % MR || n % NR || k % KR || (uintptr_t)a % 8 || (uintptr_t)b % 8 ||
      (uintptr_t)bias % 8 || (uintptr_t)out % 8)
    return EINVAL;

  const size_t bm = m, bn = n, bk = k;
  const size_t limit = PTRDIFF_MAX / sizeof(*a);
  if (bm > limit / bk || bk > limit / bn || bm > limit / bn)
    return EOVERFLOW;
  const size_t ap = bm * bk, bp = bk * bn;
  const size_t out_bytes = bm * bn * sizeof(*out);
  const size_t bias_bytes = bn * sizeof(*bias);
  const uintptr_t out_addr = (uintptr_t)out, bias_addr = (uintptr_t)bias;
  if (bp > limit - ap || ap * sizeof(*a) > UINTPTR_MAX - (uintptr_t)a ||
      bp * sizeof(*b) > UINTPTR_MAX - (uintptr_t)b ||
      out_bytes > UINTPTR_MAX - out_addr ||
      bias_bytes > UINTPTR_MAX - bias_addr)
    return EOVERFLOW;
  // Unlike A and B, bias is still read while other workers store output.
  if (out_addr < bias_addr + bias_bytes && bias_addr < out_addr + out_bytes)
    return EINVAL;

  const size_t mt = bm / MR, nt = bn / NR, kg = bk / KR;
  const size_t as = MR * bk, bs = NR * bk;
  int status = 0;
  _Float16 *pa = NULL;
  // A is [panel][k/8][row][k%8]; B is [panel][k/8][col][k%8].
#pragma omp parallel num_threads(WORKERS)
  {
    if (omp_get_num_threads() != WORKERS || !on_a100()) {
#pragma omp atomic write
      status = ENOTSUP;
    }
#pragma omp barrier
    if (!status) {
      // The shape constraints make the packing size a multiple of ALIGN.
#pragma omp single
      pa = aligned_alloc(ALIGN, (ap + bp) * sizeof(*pa));
      if (pa) {
        _Float16 *pb = pa + ap;
#pragma omp for schedule(static) nowait
        for (size_t p = 0; p < mt; ++p)
          addmm_ime_pack_a(pa + p * as, a + p * MR * bk, bk * sizeof(*a), kg);

#pragma omp for schedule(static)
        for (size_t p = 0; p < nt; ++p)
          addmm_ime_pack_b(pb + p * bs, b + p * NR, bn * sizeof(*b), kg);

#pragma omp for schedule(static) nowait
        for (size_t p = 0; p < mt; ++p) {
          const _Float16 *lhs = pa + p * as;
          _Float16 *row = out + p * MR * bn;
          for (size_t j = 0; j < nt; ++j)
            addmm_ime_tile(lhs, pb + j * bs, row + j * NR, bn * sizeof(*out),
                           kg, bias + j * NR);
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
