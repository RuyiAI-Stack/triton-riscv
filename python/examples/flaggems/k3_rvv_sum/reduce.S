    .text
    .globl flaggems_k3_rvv_sum_blocks
    .hidden flaggems_k3_rvv_sum_blocks
    .type flaggems_k3_rvv_sum_blocks,@function
# (input[blocks * 256], blocks), returns FP32 in fa0 without writing input.
# Requires naturally aligned FP32 input and A100 VLEN=1024; zero blocks return 0.
flaggems_k3_rvv_sum_blocks:
    beqz a1, .Lzero
    vsetvli t0, zero, e32, m2, ta, ma
    vmv.v.i v16, 0
    vmv.v.i v18, 0
    vmv.v.i v20, 0
    vmv.v.i v22, 0
.Lblock:
    .irp reg, v16, v18, v20, v22
    vle32.v v12, (a0)
    vfadd.vv \reg, \reg, v12
    addi a0, a0, 256
    .endr
    addi a1, a1, -1
    bnez a1, .Lblock
    vfadd.vv v16, v16, v18
    vfadd.vv v20, v20, v22
    vfadd.vv v16, v16, v20
    vmv.v.i v2, 0
    vfredosum.vs v0, v16, v2
    vfmv.f.s fa0, v0
    ret
.Lzero:
    fmv.w.x fa0, zero
    ret
    .size flaggems_k3_rvv_sum_blocks, .-flaggems_k3_rvv_sum_blocks
    .section .note.GNU-stack,"",@progbits
