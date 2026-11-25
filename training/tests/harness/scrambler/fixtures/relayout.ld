ENTRY(_start)
SECTIONS
{
    . = 0x12000;
    .text.start : ALIGN(2) { *(.text.start) }
    .text.worker : ALIGN(8) { *(.text.worker) *(.text) *(.text.*.unused) }
    .text.aligned : ALIGN(64) { *(.text.aligned) }
    .rodata : ALIGN(32) { *(.rodata) *(.rodata.*) }
    .data : ALIGN(16) { *(.data) *(.data.*) *(.sdata) *(.sdata.*) }
    .bss (NOLOAD) : ALIGN(16) { *(.bss) *(.bss.*) *(.sbss) *(.sbss.*) *(COMMON) }
    /DISCARD/ : { *(.comment) *(.riscv.attributes) *(.eh_frame) *(.note*) }
}
