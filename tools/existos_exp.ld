MEMORY
{
    ROM (rx)  : ORIGIN = 0x08000000, LENGTH = 256K
    RAM (rwx) : ORIGIN = 0x02080000, LENGTH = 256K
}

ENTRY(_start)

SECTIONS
{
    .exp_header 0x08000000 : {
        LONG(0x45585031); /* "EXP1" */
        . = 0x20;         /* EXPEmulator starts PC at EXP_ROM_ADDR + 0x20 */
    } > ROM

    .text 0x08000020 : {
        *(.text.startup)
        *(.text .text.*)
        *(.rodata .rodata.*)
        . = ALIGN(4);
        __exidx_start = .;
        *(.ARM.exidx* .gnu.linkonce.armexidx.*)
        __exidx_end = .;
        . = ALIGN(4);
        _etext = .;
    } > ROM

    _sidata = LOADADDR(.data);

    .data : {
        . = ALIGN(4);
        _sdata = .;
        *(.data .data.*)
        . = ALIGN(4);
        _edata = .;
    } > RAM AT > ROM

    .bss (NOLOAD) : {
        . = ALIGN(4);
        _sbss = .;
        *(.bss .bss.*)
        *(COMMON)
        . = ALIGN(4);
        _ebss = .;
    } > RAM
}
