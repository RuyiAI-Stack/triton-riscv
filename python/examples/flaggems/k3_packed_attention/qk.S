    .text
    .globl flaggems_k3_qk
    .hidden flaggems_k3_qk
    .type flaggems_k3_qk,@function
# (Q[128], K[tiles*8][128], scores[tiles*8], tiles), half/half/float.
# Requires tiles > 0 and 8-byte alignment for K. A100 VLEN must be 1024.
flaggems_k3_qk:
    addi sp, sp, -2048
.Ltile:
    mv t0, a1
    mv t1, sp
    li t2, 16
.Lpack:
    # Pack K[token][depth_group][8] into K[depth_group][token][8].
    .set token, 0
    .rept 8
    ld t3, (token * 256)(t0)
    ld t4, (token * 256 + 8)(t0)
    sd t3, (token * 16)(t1)
    sd t4, (token * 16 + 8)(t1)
    .set token, token + 1
    .endr
    addi t0, t0, 16
    addi t1, t1, 128
    addi t2, t2, -1
    bnez t2, .Lpack

    vsetvli t6, zero, e32, m2, ta, ma
    vmv.v.i v16, 0
    mv t0, a0
    mv t1, sp
    li t2, 16
.Ldepth:
    vsetvli t6, zero, e16, m1, ta, ma
    vmv.v.i v8, 0
    # Load the one useful Q row; preserve the other seven zero rows.
    vsetivli zero, 8, e16, m1, tu, ma
    vle16.v v8, (t0)
    vsetvli t6, zero, e16, m1, ta, ma
    vle16.v v4, (t1)
    smt.vfwmadot v16, v8, v4
    addi t0, t0, 16
    addi t1, t1, 128
    addi t2, t2, -1
    bnez t2, .Ldepth
    vsetivli zero, 8, e32, m2, ta, ma
    vse32.v v16, (a2)
    li t3, 2048
    add a1, a1, t3
    addi a2, a2, 32
    addi a3, a3, -1
    bnez a3, .Ltile
    add sp, sp, t3
    ret
    .size flaggems_k3_qk, .-flaggems_k3_qk
    .section .note.GNU-stack,"",@progbits
