    .text

    .macro entry name
    .p2align 4
    .globl \name
    .hidden \name
    .type \name,@function
\name:
    .endm

    entry addmm_ime_pack_a
    vsetivli zero, 16, e64, m1, ta, ma
1:
    addi t0, a1, 8
    vlse64.v v8, (a1), a2
    vlse64.v v9, (t0), a2
    vsseg2e64.v v8, (a0)
    addi a1, a1, 16
    addi a0, a0, 256
    addi a3, a3, -1
    bnez a3, 1b
    ret
    .size addmm_ime_pack_a, .-addmm_ime_pack_a

    entry addmm_ime_pack_b
    li t1, 32
    vsetvli zero, t1, e16, m1, ta, ma
1:
    .irp reg, v8, v9, v10, v11, v12, v13, v14, v15
    vle16.v \reg, (a1)
    add a1, a1, a2
    .endr
    vsseg8e16.v v8, (a0)
    addi a0, a0, 512
    addi a3, a3, -1
    bnez a3, 1b
    ret
    .size addmm_ime_pack_b, .-addmm_ime_pack_b

    .macro dots lhs0, lhs1, rhs0, rhs1, rhs2, rhs3
    smt.vfwmadot v16, \lhs0, \rhs0
    smt.vfwmadot v18, \lhs0, \rhs1
    smt.vfwmadot v20, \lhs0, \rhs2
    smt.vfwmadot v22, \lhs0, \rhs3
    smt.vfwmadot v24, \lhs1, \rhs0
    smt.vfwmadot v26, \lhs1, \rhs1
    smt.vfwmadot v28, \lhs1, \rhs2
    smt.vfwmadot v30, \lhs1, \rhs3
    .endm

    .macro add_bias top, bottom
    vluxei16.v v9, (a5), v8
    vfwadd.wv \top, \top, v9
    vfwadd.wv \bottom, \bottom, v9
    addi a5, a5, 16
    .endm

    entry addmm_ime_tile
    vsetvli t6, zero, e32, m8, ta, ma
    vmv.v.i v16, 0
    vmv.v.i v24, 0
    vsetvli t6, zero, e16, m1, ta, ma
    andi t0, a4, 1
    beqz t0, .Lpair
    vl2re16.v v0, (a0)
    vl4re16.v v4, (a1)
    dots v0, v1, v4, v5, v6, v7
    addi a0, a0, 256
    addi a1, a1, 512
    addi a4, a4, -1
    beqz a4, .Lstore
.Lpair:
    addi t0, a0, 256
    addi t1, a1, 512
    vl2re16.v v0, (a0)
    vl4re16.v v4, (a1)
    vl2re16.v v8, (t0)
    vl4re16.v v12, (t1)
    dots v0, v1, v4, v5, v6, v7
    addi a0, a0, 512
    addi a1, a1, 1024
    dots v8, v9, v12, v13, v14, v15
    addi a4, a4, -2
    bnez a4, .Lpair

.Lstore:
    vsetvli t6, zero, e16, m1, ta, ma
    # Each accumulator is an 8x8 row-major subtile.
    # Reuse each 8-column bias slice for both row blocks.
    vid.v v8
    vand.vi v8, v8, 7
    vsll.vi v8, v8, 1
    add_bias v16, v24
    add_bias v18, v26
    add_bias v20, v28
    add_bias v22, v30
    vfncvt.f.f.w v0, v16
    vfncvt.f.f.w v1, v18
    vfncvt.f.f.w v2, v20
    vfncvt.f.f.w v3, v22
    vfncvt.f.f.w v4, v24
    vfncvt.f.f.w v5, v26
    vfncvt.f.f.w v6, v28
    vfncvt.f.f.w v7, v30

    # Each narrowed tile has two 64-bit chunks per row; scatter at row stride.
    vsetivli zero, 16, e64, m1, ta, ma
    vid.v v8
    vsrl.vi v9, v8, 1
    vand.vi v8, v8, 1
    vsll.vi v8, v8, 3
    vmacc.vx v8, a3, v9
    slli t1, a3, 3
    add t1, t1, a2
    .irp reg, v0, v1, v2, v3
    vsuxei64.v \reg, (a2), v8
    addi a2, a2, 16
    .endr
    .irp reg, v4, v5, v6, v7
    vsuxei64.v \reg, (t1), v8
    addi t1, t1, 16
    .endr
    ret
    .size addmm_ime_tile, .-addmm_ime_tile
    .section .note.GNU-stack,"",@progbits
