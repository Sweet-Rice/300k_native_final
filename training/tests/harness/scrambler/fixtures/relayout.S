/* Static, non-relaxed RV32IMC relocation and alignment proof. */
.option norelax
.section .text.start,"ax",@progbits
.globl _start
.type _start,@function
_start:
    lui sp, %hi(_stack_end)
    addi sp, sp, %lo(_stack_end)
    li s0, 1
    li t0, 3
backward_target:
    addi t0, t0, -1
    bnez t0, backward_target
    beq zero, zero, forward_target
    addi s0, s0, -100
forward_target:
    c.li s1, 0
    c.beqz s1, compressed_target
    c.addi s0, -10
compressed_target:
    /* A distant LO consumer must use the original HI PC, not its own PC. */
.Lload_hi:
    auipc s2, %pcrel_hi(global_var)
    addi t1, zero, 7
    lw s3, %pcrel_lo(.Lload_hi)(s2)
.Lstore_hi:
    auipc s2, %pcrel_hi(observed)
    addi t1, t1, 0
    sw t1, %pcrel_lo(.Lstore_hi)(s2)
    /* Absolute HI/LO fragments and a genuine CALL_PLT pair. */
    lui t0, %hi(global_var)
    lw t1, %lo(global_var)(t0)
    li a0, 17
    call compute
.Lresult_hi:
    auipc t0, %pcrel_hi(result)
    sw a0, %pcrel_lo(.Lresult_hi)(t0)
    call aligned_helper
    /* Keep the original nop; randomized lengths may need another padding nop. */
    c.addi s0, 1
    c.nop
    .balign 4
.globl four_aligned_label
four_aligned_label:
.Lrelative_hi:
    auipc t0, %pcrel_hi(relative_table)
    addi t0, t0, %pcrel_lo(.Lrelative_hi)
    lw t1, 0(t0)
    add t1, t1, t0
    jalr zero, t1, 0
relative_target:
    addi s0, s0, 2
.Labsolute_hi:
    auipc t0, %pcrel_hi(absolute_table)
    lw t1, %pcrel_lo(.Labsolute_hi)(t0)
    jalr zero, t1, 0
absolute_target:
    addi s0, s0, 4
.globl fixture_exit
fixture_exit:
    ebreak
.size _start, .-_start

.section .text.aligned,"ax",@progbits
.balign 64
.globl aligned_helper
.type aligned_helper,@function
aligned_helper:
    addi a0, a0, 0
    ret
.size aligned_helper, .-aligned_helper

.section .rodata.tables,"a",@progbits
.balign 32
.globl relative_table
relative_table:
    .word relative_target - relative_table
.globl absolute_table
absolute_table:
    .word absolute_target
.globl pointer_data
pointer_data:
    .word global_var

.section .bss.stack,"aw",@nobits
.balign 16
_stack:
    .space 1024
.globl _stack_end
_stack_end:
