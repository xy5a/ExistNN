#!/usr/bin/env python3
"""Standalone Unicorn ARM926EJ-S ExistOS v2 (.exp) headless emulator."""

import argparse
import os
import pathlib
import struct
import sys
import time

from unicorn import Uc, UC_ARCH_ARM, UC_MODE_ARM, UC_HOOK_INTR, UcError
from unicorn.arm_const import (
    UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2, UC_ARM_REG_R3,
    UC_ARM_REG_SP, UC_ARM_REG_LR, UC_ARM_REG_PC, UC_ARM_REG_CPSR,
)

ROM_BASE = 0x08000000
ROM_SIZE = 256 * 1024
RAM_BASE = 0x02080000
RAM_SIZE = 256 * 1024
ENTRY_PC = ROM_BASE + 0x20


def read_cstr(mu: Uc, addr: int, max_len: int = 256) -> str:
    data = mu.mem_read(addr, max_len)
    nul = data.find(b"\x00")
    if nul >= 0:
        data = data[:nul]
    return data.decode("utf-8", errors="replace")


def run_exp(exp_path: pathlib.Path, rootfs: pathlib.Path, quiet: bool = False) -> int:
    exp_bytes = exp_path.read_bytes()
    if len(exp_bytes) < 0x24 or exp_bytes[:4] not in (b"1PXE", b"EXP1"):
        raise ValueError(f"Invalid .exp header in {exp_path}")
    if len(exp_bytes) > ROM_SIZE:
        raise ValueError(f".exp size {len(exp_bytes)} exceeds 256 KB ROM")

    mu = Uc(UC_ARCH_ARM, UC_MODE_ARM)
    mu.mem_map(ROM_BASE, ROM_SIZE)
    mu.mem_map(RAM_BASE, RAM_SIZE)
    mu.mem_write(ROM_BASE, exp_bytes)
    mu.reg_write(UC_ARM_REG_SP, RAM_BASE + RAM_SIZE)

    t0 = time.perf_counter()
    open_files: dict[int, object] = {}
    out_chunks: list[str] = []
    state = {"exited": False, "swi_count": 0}

    def hook_intr(uc: Uc, intno: int, _user_data) -> None:
        if intno != 2:  # ARM SWI / SVC
            raise RuntimeError(f"Unexpected ARM interrupt {intno} at PC=0x{uc.reg_read(UC_ARM_REG_PC):08X}")
        cpsr = uc.reg_read(UC_ARM_REG_CPSR)
        pc = uc.reg_read(UC_ARM_REG_PC)
        if cpsr & 0x20:
            insn = struct.unpack("<H", uc.mem_read(pc - 2, 2))[0]
            imm = insn & 0xFF
        else:
            insn = struct.unpack("<I", uc.mem_read(pc - 4, 4))[0]
            imm = insn & 0x00FFFFFF

        state["swi_count"] += 1
        r0 = uc.reg_read(UC_ARM_REG_R0)
        r1 = uc.reg_read(UC_ARM_REG_R1)
        r2 = uc.reg_read(UC_ARM_REG_R2)

        if imm == 0xD701:  # llapi_delay_ms
            return
        elif imm == 0xD702:  # llapi_putc
            ch = chr(r0 & 0xFF)
            out_chunks.append(ch)
            if not quiet:
                sys.stdout.write(ch)
                sys.stdout.flush()
            return
        elif imm == 0xD703:  # llapi_get_ram_size
            uc.reg_write(UC_ARM_REG_R0, RAM_SIZE)
            return
        elif imm == 0xD704:  # llapi_get_tick_ms
            uc.reg_write(UC_ARM_REG_R0, int((time.perf_counter() - t0) * 1000) & 0xFFFFFFFF)
            return
        elif imm == 0xD705:  # llapi_get_tick_us
            uc.reg_write(UC_ARM_REG_R0, int((time.perf_counter() - t0) * 1_000_000) & 0xFFFFFFFF)
            return
        elif imm in (0xD70E, 0xD70F, 0xD7AA):  # disp / perf_level
            return
        elif imm == 0xD7A1:  # llapi_exit
            state["exited"] = True
            uc.emu_stop()
            return
        elif imm == 0xEE8E:  # ll_fs_get_fobj_sz
            uc.reg_write(UC_ARM_REG_R0, 2144)
            return
        elif imm == 0xEE7B:  # ll_fs_open(fobj, path, flags)
            path_str = read_cstr(uc, r1).lstrip("/")
            host_path = (rootfs / path_str).resolve()
            try:
                host_path.relative_to(rootfs.resolve())
                if not host_path.is_file():
                    uc.reg_write(UC_ARM_REG_R0, 0xFFFFFFFE)  # -2
                    return
                f = open(host_path, "rb")
                open_files[r0] = f
                uc.reg_write(UC_ARM_REG_R0, 0)
            except Exception:
                uc.reg_write(UC_ARM_REG_R0, 0xFFFFFFFE)
            return
        elif imm == 0xEE7C:  # ll_fs_close(fobj)
            f = open_files.pop(r0, None)
            if f is not None:
                f.close()
            uc.reg_write(UC_ARM_REG_R0, 0)
            return
        elif imm == 0xEE7E:  # ll_fs_read(fobj, dst, size)
            f = open_files.get(r0)
            if f is None:
                uc.reg_write(UC_ARM_REG_R0, 0xFFFFFFFF)
                return
            data = f.read(r2)
            if data:
                uc.mem_write(r1, data)
            uc.reg_write(UC_ARM_REG_R0, len(data))
            return
        elif imm == 0xEE80:  # ll_fs_seek(fobj, offset, whence)
            f = open_files.get(r0)
            if f is None:
                uc.reg_write(UC_ARM_REG_R0, 0xFFFFFFFF)
                return
            off = struct.unpack("<i", struct.pack("<I", r1))[0]
            pos = f.seek(off, r2)
            uc.reg_write(UC_ARM_REG_R0, pos & 0xFFFFFFFF)
            return
        else:
            raise RuntimeError(f"Unhandled SWI 0x{imm:X} at PC=0x{pc:08X}")

    mu.hook_add(UC_HOOK_INTR, hook_intr)

    try:
        mu.emu_start(ENTRY_PC, ROM_BASE + ROM_SIZE)
    except UcError as exc:
        pc = mu.reg_read(UC_ARM_REG_PC)
        sp = mu.reg_read(UC_ARM_REG_SP)
        lr = mu.reg_read(UC_ARM_REG_LR)
        sys.stderr.write(f"\n[EMU CRASH] {exc} | PC=0x{pc:08X} LR=0x{lr:08X} SP=0x{sp:08X}\n")
        return 1
    finally:
        for f in open_files.values():
            try:
                f.close()
            except Exception:
                pass

    elapsed = time.perf_counter() - t0
    if not quiet:
        sys.stderr.write(f"\n[EMU DONE] exited={state['exited']} swis={state['swi_count']} wall={elapsed:.2f}s\n")
    return 0 if state["exited"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Run ExistOS v2 .exp binary in Unicorn ARM926EJ-S emulator.")
    ap.add_argument("exp", type=pathlib.Path, help="Path to .exp binary")
    ap.add_argument("--rootfs", type=pathlib.Path, required=True, help="Host directory mounted as LittleFS root")
    ap.add_argument("--quiet", action="store_true", help="Suppress live stdout")
    args = ap.parse_args()
    return run_exp(args.exp, args.rootfs, quiet=args.quiet)


if __name__ == "__main__":
    sys.exit(main())
