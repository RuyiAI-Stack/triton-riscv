    .text
    .p2align 4
    .globl mv_rvv_rows
    .hidden mv_rvv_rows
    .type mv_rvv_rows,@function
# (matrix, vec, out, cols, rows), contiguous row-major FP16, 2-byte aligned.
# Caller guarantees A100 VLEN=1024, cols > 0 and divisible by 128, rows > 0
# and divisible by 4, and out disjoint from both inputs.
mv_rvv_rows:
    slli t0, a3, 1             # Row stride in bytes.
    srli t1, a3, 7             # Number of 128-column chunks.
    li a5, 128
    vsetvli zero, a5, e32, m4, ta, ma
    vmv.v.i v12, 0             # Dedicated +0 reduction seed in v12[0].

.Lrows:
    add t2, a0, t0
    add t3, t2, t0
    add t4, t3, t0
    mv t5, a1
    mv t6, t1

    # Four FP32 m4 accumulators: v16, v20, v24, v28 (in row order).
    vmv.v.i v16, 0
    vmv.v.i v20, 0
    vmv.v.i v24, 0
    vmv.v.i v28, 0
    vsetvli zero, a5, e16, m2, ta, ma
.Lcols:
    # Shared FP16 m2 input at v0; the four row inputs start at v2/v4/v6/v8.
    vle16.v v0, (t5)
    vle16.v v2, (a0)
    vle16.v v4, (t2)
    vle16.v v6, (t3)
    vle16.v v8, (t4)
    vfwmacc.vv v16, v2, v0
    vfwmacc.vv v20, v4, v0
    vfwmacc.vv v24, v6, v0
    vfwmacc.vv v28, v8, v0
    addi t5, t5, 256
    addi a0, a0, 256
    addi t2, t2, 256
    addi t3, t3, 256
    addi t4, t4, 256
    addi t6, t6, -1
    bnez t6, .Lcols

    vsetvli zero, a5, e32, m4, ta, ma
    vfredosum.vs v0, v16, v12
    vfredosum.vs v1, v20, v12
    vfredosum.vs v2, v24, v12
    vfredosum.vs v3, v28, v12
    vfmv.f.s ft0, v0
    vfmv.f.s ft1, v1
    vfmv.f.s ft2, v2
    vfmv.f.s ft3, v3
    fcvt.h.s ft0, ft0
    fcvt.h.s ft1, ft1
    fcvt.h.s ft2, ft2
    fcvt.h.s ft3, ft3
    fsh ft0, 0(a2)
    fsh ft1, 2(a2)
    fsh ft2, 4(a2)
    fsh ft3, 6(a2)
    mv a0, t4                  # Row 3 cursor now points just past this group.
    addi a2, a2, 8
    addi a4, a4, -4
    bnez a4, .Lrows
    ret
    .size mv_rvv_rows, .-mv_rvv_rows
    .section .note.GNU-stack,"",@progbits
