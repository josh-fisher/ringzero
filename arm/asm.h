// asm.h: one AArch64 source for Mach-O (macOS, leading '_' on C symbols) and ELF (Linux, Android).
// Rules for every .S here: AAPCS64, x18 never touched (platform register on Apple and Android),
// v8-v15 low halves saved when used, '//' comments only (';' is a comment on Mach-O, a separator on ELF).
#ifndef RZ_ASM_H
#define RZ_ASM_H

.macro FUNC name
#ifdef __APPLE__
    .globl _\name
    .p2align 4
_\name:
#else
    .globl \name
    .type \name, %function
    .p2align 4
\name:
#endif
.endm

// tail call / branch to another FUNC symbol
.macro BSYM name
#ifdef __APPLE__
    b _\name
#else
    b \name
#endif
.endm

.macro SAVE_D8_D15
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
.endm

.macro RESTORE_D8_D15
    ldp d10, d11, [sp, #16]
    ldp d12, d13, [sp, #32]
    ldp d14, d15, [sp, #48]
    ldp d8, d9, [sp], #64
.endm

#endif
