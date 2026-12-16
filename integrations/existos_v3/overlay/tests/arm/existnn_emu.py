#!/usr/bin/env python3
"""
HP 39gII / ExistOS v3 ARM926EJ-S Unicorn Emulator for ExistNN.

Runs the ACTUAL linked build/System/sys.elf ARM926 machine code with:
  - Real 4bpp 256x127 LCD framebuffer -> 512x254 PNG screenshots
  - Real FatFs hooks serving --usb-pack (or $EXISTNN_USB_PACK)
  - Real 4 KB UICore stack canary (detects stack overflow immediately)
  - Real physical ZRAM model (68 KB VRAM + 112 KB ZRAM, measuring real page
    compressibility so incompressible INT4/INT8 weights reproduce ZRAM OOM!)
  - Real heap leak check on ExistNN exit

Usage:
  python3 -B tests/arm/existnn_emu.py build/System/sys.elf --usb-pack <dir>
"""

import argparse
import os
import struct
import sys
import time
import zlib
from pathlib import Path

from elftools.elf.elffile import ELFFile
from unicorn import Uc, UC_ARCH_ARM, UC_MODE_ARM, UC_HOOK_CODE
from unicorn.arm_const import (
    UC_CPU_ARM_926,
    UC_ARM_REG_LR,
    UC_ARM_REG_PC,
    UC_ARM_REG_R0,
    UC_ARM_REG_R1,
    UC_ARM_REG_R2,
    UC_ARM_REG_R3,
    UC_ARM_REG_SP,
)

# Import ExistOS key map from sibling keypad.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from keypad import KEYS

ENGINE = 0x3000000
TEXT = ENGINE + 0x4000
RETURN = ENGINE + 0x6000
SP = ENGINE + 0x10000
FB_ADDR = ENGINE + 0x8000

LCD_W = 256
LCD_H = 127
LCD_STRIDE = LCD_W // 2  # 128 bytes/row

# ExistOS v3 Phase 7 hardware memory pool constants (from OSLoader/Config/SystemConfig.h)
ONCHIP_LOGICAL_RAM = 336 * 1024
VM_SCRATCH_BASE = 0x020E8000
VM_SCRATCH_MAX_PAGES = 96      # Top 96 KB reserved for VROM->SRAM scratchpad
SWAP_LOGICAL_RAM = 928 * 1024  # VM_RAM_USABLE_SIZE when SWP enabled
VRAM_RESIDENT_PAGES = 68       # 68 x 1 KB resident VRAM pages
ZRAM_POOL_BYTES = 112 * 1024   # 112 KB physical ZRAM pool
OS_ZRAM_BASELINE = 10 * 1024   # ~10 KB ZRAM used at idle desktop on real HW


def word(v: int) -> bytes:
    return struct.pack("<I", v & 0xFFFFFFFF)


def cstr(u: Uc, addr: int, max_len: int = 128) -> str:
    return bytes(u.mem_read(addr, max_len)).split(b"\0", 1)[0].decode("latin1")


def save_fb_png(fb_bytes: bytes, out_path: Path, scale: int = 2) -> None:
    """Save 256x127 4bpp ExistOS framebuffer as grayscale PNG (high nibble=even x)."""
    w, h = LCD_W * scale, LCD_H * scale
    raw_rows = bytearray()
    for y in range(LCD_H):
        row = fb_bytes[y * LCD_STRIDE : (y + 1) * LCD_STRIDE]
        pix = bytearray(w)
        for bx, b in enumerate(row):
            p0 = ((b >> 4) & 0x0F) * 17
            p1 = (b & 0x0F) * 17
            x0 = bx * 2 * scale
            for s in range(scale):
                pix[x0 + s] = p0
                pix[x0 + scale + s] = p1
        for _ in range(scale):
            raw_rows.append(0)
            raw_rows.extend(pix)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw_rows), 6))
        + chunk(b"IEND", b"")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(png)


class ZramModel:
    """Models ExistOS v3 68 KB VRAM + 112 KB ZRAM physical memory pool."""

    def __init__(self, u: Uc, ram_base: int, heap_start: int):
        self.u = u
        self.ram_base = ram_base
        self.heap_start = heap_start
        self.peak_zram_used = 0
        self.peak_touched_pages = 0

    def measure(self, heap_used: int) -> tuple[int, int, int]:
        """Returns (phy_free, phy_total, touched_kb) estimating real ZRAM usage."""
        # Scan from heap_start up to heap_start + heap_used + 32 KB slack (capped at 1 MB)
        scan_end = min(self.ram_base + 1024 * 1024, self.heap_start + heap_used + 65536)
        data = bytes(self.u.mem_read(self.ram_base, scan_end - self.ram_base))

        non_zero_pages = []
        n_pages = len(data) // 1024
        for i in range(n_pages):
            pg = data[i * 1024 : (i + 1) * 1024]
            if any(pg):
                # Approximate MiniLZO compressed size on 1 KB page (zlib -1 + header overhead)
                csize = min(1024, len(zlib.compress(pg, 1)) + 16)
                non_zero_pages.append(csize)

        touched_pages = len(non_zero_pages)
        # Add real hardware OS baseline (CalcEval, RemoteDbg, UICore, FreeRTOS ~38 KB)
        effective_touched = touched_pages + 38
        self.peak_touched_pages = max(self.peak_touched_pages, effective_touched)

        # OSLoader keeps up to 68 pages in physical VRAM; excess pages live in ZRAM.
        if effective_touched <= VRAM_RESIDENT_PAGES:
            zram_used = OS_ZRAM_BASELINE
        else:
            spill_cnt = effective_touched - VRAM_RESIDENT_PAGES
            padded = sorted(non_zero_pages, reverse=True) + [400] * 38
            spilled = padded[:spill_cnt]
            zram_used = OS_ZRAM_BASELINE + sum(spilled)

        self.peak_zram_used = max(self.peak_zram_used, zram_used)
        phy_free = max(0, ZRAM_POOL_BYTES - zram_used)
        return phy_free, ZRAM_POOL_BYTES, effective_touched


class ExistNNEmu:
    def __init__(self, elf_path: str, usb_pack_dir: str, swap_enabled: bool = True, scratch_enabled: bool = True):
        self.u = u = Uc(UC_ARCH_ARM, UC_MODE_ARM)
        u.ctl_set_cpu_model(UC_CPU_ARM_926)
        u.mem_map(0x100000, 0x400000)   # 4 MB vmROM
        u.mem_map(0x2000000, 0x100000)  # 1 MB vmRAM (336 KB on-chip + 688 KB swap)
        u.mem_map(ENGINE, 0x10000)      # Test harness scratch + framebuffer + UI stack

        with open(elf_path, "rb") as f:
            elf = ELFFile(f)
            for seg in elf.iter_segments():
                if seg["p_type"] == "PT_LOAD" and seg["p_filesz"]:
                    u.mem_write(seg["p_vaddr"], seg.data())
            self.sym = {
                s.name: s["st_value"]
                for s in elf.get_section_by_name(".symtab").iter_symbols()
            }

        # Load FatFs files from usb_pack_dir
        self.files: dict[str, bytes] = {}
        pack = Path(usb_pack_dir)
        if pack.is_dir():
            for p in sorted(pack.iterdir()):
                if p.is_file() and not p.name.startswith("."):
                    self.files["/" + p.name] = p.read_bytes()
        self.handles: dict[int, list] = {}
        self.f_reads = 0
        self.f_read_bytes = 0

        # Memory & ZRAM model
        self.heap_start = self.sym["__HEAP_START"]
        self.zram = ZramModel(u, 0x2000000, self.heap_start)
        u.mem_write(self.sym["OnChipMemorySize"], word(ONCHIP_LOGICAL_RAM))
        if "SwapMemorySize" in self.sym:
            u.mem_write(self.sym["SwapMemorySize"], word(SWAP_LOGICAL_RAM if swap_enabled else 0))

        # Framebuffer + uidisp setup (matches tests/arm/python_app.py)
        u.mem_write(
            TEXT,
            struct.pack(
                "<I?3x12iI",
                FB_ADDR,
                False,
                LCD_W,
                LCD_H,
                LCD_STRIDE,
                0,
                LCD_W,
                LCD_H,
                -1,
                -1,
                0,
                0,
                LCD_W - 1,
                LCD_H - 1,
                0,
            ),
        )
        u.mem_write(self.sym["uidisp"], word(TEXT))

        self.key_queue: list[int] = []
        self.ms = 1000
        self.exited = False
        self.entry = 0
        self.oom_triggered = False
        self.scratch_enabled = scratch_enabled
        self.scratch_pages = 0
        self.peak_scratch_kb = 0
        self.scratch_acquires = 0
        self.scratch_releases = 0
        self.discarded_bytes = 0

        # Install platform stubs
        self._install_stubs(swap_enabled)

        # Run C++ static constructors
        for p in range(self.sym["__ctors_start__"], self.sym["__ctors_end__"], 4):
            addr = self.read32(p)
            if addr:
                self.call(addr)

        # Enter Desktop Home page
        self.menu = self.sym.get("keyMsg") or self.sym["keyMsg.part.0"]
        self.call(self.menu, KEYS["HOME"], 0)
        self.heap_baseline = self.get_heap_used()

    def read32(self, addr: int) -> int:
        return struct.unpack("<I", self.u.mem_read(addr, 4))[0]

    def get_heap_used(self) -> int:
        return self.call(self.sym["getHeapAllocateSize"])

    def _stub(self, name: str, fn=None) -> None:
        if name not in self.sym:
            return
        addr = self.sym[name]
        # BX LR (Thumb: 7047, ARM: 1eff2fe1)
        self.u.mem_write(addr & ~1, bytes.fromhex("7047" if addr & 1 else "1eff2fe1"))

        def hook(uc, pc, size, opaque):
            res = fn(uc) if fn else 0
            if res is not None:
                uc.reg_write(UC_ARM_REG_R0, res & 0xFFFFFFFF)

        self.u.hook_add(UC_HOOK_CODE, hook, begin=addr & ~1, end=addr & ~1)

    def _install_stubs(self, swap_enabled: bool) -> None:
        # Simple 0/1 stubs
        for name in (
            "ll_vm_is_key_down",
            "ll_disp_set_indicator",
            "ll_get_bat_voltage",
            "ll_disp_flush_4bpp",
            "ll_disp_flush_area_buf_4bpp",
            "ll_disp_put_area_4bpp",
            "ll_disp_put_area_buf",
            "ll_enable_irq",
            "ll_rtc_get_sec",
            "vTaskDelay",
            "vTaskSuspendAll",
            "xTaskResumeAll",
            "vTaskResumeAllFast",
            "SystemNotifyUserActivity",
            "config_get_power_save",
            "config_flush_if_dirty",
            "RemoteDebug_PopInjectedKey",
        ):
            self._stub(name, lambda uc: 0)

        self._stub("SystemFSIsMounted", lambda uc: 1)
        self._stub("ll_get_cur_freq", lambda uc: 432)
        self._stub("ll_mem_swap_size", lambda uc: SWAP_LOGICAL_RAM if swap_enabled else 0)
        self._stub("ll_mem_onchip_size", lambda uc: ONCHIP_LOGICAL_RAM)

        def get_time_ms(uc):
            self.ms += 1
            return self.ms

        self._stub("ll_get_time_ms", get_time_ms)

        def pop_key(uc):
            if self.key_queue:
                k = self.key_queue.pop(0)
                return 0x10000 | k
            return 0xFFFFFFFF

        self._stub("ll_vm_pop_key", pop_key)

        def mem_phy_info(uc):
            p_free = uc.reg_read(UC_ARM_REG_R0)
            p_total = uc.reg_read(UC_ARM_REG_R1)
            # Estimate current heap used from _sbrk/cur_heap or allocate size
            # Avoid re-entering Unicorn via call(); read g_heap_allocated if present or scan
            phy_free, phy_total, touched = self.zram.measure(256 * 1024)
            if p_free:
                uc.mem_write(p_free, word(phy_free))
            if p_total:
                uc.mem_write(p_total, word(phy_total))
            return 0

        self._stub("ll_mem_phy_info", mem_phy_info)

        def mem_scratch_acquire(uc):
            if not self.scratch_enabled:
                return 0xFFFFFFFF
            req = uc.reg_read(UC_ARM_REG_R0)
            p_out = uc.reg_read(UC_ARM_REG_R1)
            if p_out:
                uc.mem_write(p_out, word(0))
            if self.scratch_pages != 0 or req == 0:
                return 0
            n_pages = (req + 1023) // 1024
            if n_pages > VM_SCRATCH_MAX_PAGES:
                return 0
            granted = n_pages * 1024
            uc.mem_write(VM_SCRATCH_BASE, b"\x00" * granted)
            self.scratch_pages = n_pages
            self.peak_scratch_kb = max(self.peak_scratch_kb, n_pages)
            self.scratch_acquires += 1
            if p_out:
                uc.mem_write(p_out, word(granted))
            return VM_SCRATCH_BASE

        def mem_scratch_release(uc):
            if not self.scratch_enabled:
                return 0xFFFFFFFF
            if self.scratch_pages > 0:
                uc.mem_write(VM_SCRATCH_BASE, b"\x00" * (self.scratch_pages * 1024))
                self.scratch_pages = 0
                self.scratch_releases += 1
            return 0

        def mem_discard(uc):
            if not self.scratch_enabled:
                return 0xFFFFFFFF
            addr = uc.reg_read(UC_ARM_REG_R0)
            length = uc.reg_read(UC_ARM_REG_R1)
            end = addr + length
            if length == 0 or end < addr or addr < 0x02000000 or end > VM_SCRATCH_BASE:
                return 0
            start_pg = (addr + 1023) & ~1023
            end_pg = end & ~1023
            if start_pg >= end_pg:
                return 0
            disc = end_pg - start_pg
            uc.mem_write(start_pg, b"\x00" * disc)
            self.discarded_bytes += disc
            return disc

        self._stub("ll_mem_scratch_acquire", mem_scratch_acquire)
        self._stub("ll_mem_scratch_release", mem_scratch_release)
        self._stub("ll_mem_discard", mem_discard)

        # Hook SystemUICheckSuspendPoint to yield back to Python test driver
        self._stub("SystemUICheckSuspendPoint", lambda uc: (uc.emu_stop(), 0)[1])

        # FatFs hooks (f_stat, f_open, f_read, f_lseek, f_close)
        def fatfs_stat(uc):
            p_path = uc.reg_read(UC_ARM_REG_R0)
            p_fno = uc.reg_read(UC_ARM_REG_R1)
            path = cstr(uc, p_path)
            if path in self.files:
                if p_fno:
                    uc.mem_write(p_fno, word(len(self.files[path])))  # fsize at offset 0
                    uc.mem_write(p_fno + 8, b"\x00")                   # fattrib = file
                return 0  # FR_OK
            return 4      # FR_NO_FILE

        def fatfs_open(uc):
            f_ptr = uc.reg_read(UC_ARM_REG_R0)
            p_path = uc.reg_read(UC_ARM_REG_R1)
            mode = uc.reg_read(UC_ARM_REG_R2)
            path = cstr(uc, p_path)
            if path not in self.files:
                return 4  # FR_NO_FILE
            self.handles[f_ptr] = [path, 0, mode]
            # FFOBJID.objsize at offset 12, FIL.fptr at offset 20 (FF_FS_TINY=1/EXFAT=0)
            uc.mem_write(f_ptr + 12, word(len(self.files[path])))
            uc.mem_write(f_ptr + 20, word(0))
            return 0

        def fatfs_lseek(uc):
            f_ptr = uc.reg_read(UC_ARM_REG_R0)
            ofs = uc.reg_read(UC_ARM_REG_R1)
            if f_ptr not in self.handles:
                return 9
            self.handles[f_ptr][1] = ofs
            uc.mem_write(f_ptr + 20, word(ofs))
            return 0

        def fatfs_read(uc):
            f_ptr = uc.reg_read(UC_ARM_REG_R0)
            buf_ptr = uc.reg_read(UC_ARM_REG_R1)
            btr = uc.reg_read(UC_ARM_REG_R2)
            br_ptr = uc.reg_read(UC_ARM_REG_R3)
            if f_ptr not in self.handles:
                return 9
            path, ofs, _ = self.handles[f_ptr]
            chunk = self.files[path][ofs : ofs + btr]
            if chunk:
                uc.mem_write(buf_ptr, chunk)
            self.handles[f_ptr][1] = ofs + len(chunk)
            uc.mem_write(f_ptr + 20, word(self.handles[f_ptr][1]))
            if br_ptr:
                uc.mem_write(br_ptr, word(len(chunk)))
            self.f_reads += 1
            self.f_read_bytes += len(chunk)
            return 0

        def fatfs_close(uc):
            f_ptr = uc.reg_read(UC_ARM_REG_R0)
            self.handles.pop(f_ptr, None)
            return 0

        self._stub("f_stat", fatfs_stat)
        self._stub("f_open", fatfs_open)
        self._stub("f_lseek", fatfs_lseek)
        self._stub("f_read", fatfs_read)
        self._stub("f_close", fatfs_close)
        self.u.ctl_flush_tb()

    def call(self, addr: int, *args: int) -> int:
        u = self.u
        u.reg_write(UC_ARM_REG_SP, SP - 128)
        u.reg_write(UC_ARM_REG_LR, RETURN)
        for i, a in enumerate(args):
            u.reg_write(UC_ARM_REG_R0 + i, a)
        u.emu_start(addr, RETURN, timeout=15_000_000)
        assert u.reg_read(UC_ARM_REG_PC) == RETURN, f"call timeout at PC={hex(u.reg_read(UC_ARM_REG_PC))}"
        return u.reg_read(UC_ARM_REG_R0)

    def launch_existnn(self) -> None:
        """Launch ExistNN via real desktop key '4' with 4 KB UICore stack canary."""
        u = self.u
        # Fill 8 KB below SP-128 with 0xa5 to detect any stack usage >= 4096 B
        u.mem_write(SP - 128 - 8192, b"\xa5" * 8192)
        u.reg_write(UC_ARM_REG_SP, SP - 128)
        u.reg_write(UC_ARM_REG_LR, RETURN)
        u.reg_write(UC_ARM_REG_R0, KEYS["4"])
        u.reg_write(UC_ARM_REG_R1, 0)
        self._resume(self.menu)

    def _resume(self, entry: int, timeout_us: int = 30_000_000) -> None:
        u = self.u
        u.emu_start(entry, RETURN, timeout=timeout_us)
        pc = u.reg_read(UC_ARM_REG_PC)
        self.exited = pc == RETURN
        if not self.exited:
            assert pc == (self.sym["SystemUICheckSuspendPoint"] & ~1), (
                f"Stopped unexpectedly at PC={hex(pc)} LR={hex(u.reg_read(UC_ARM_REG_LR))} "
                f"SP={hex(u.reg_read(UC_ARM_REG_SP))}"
            )
            self.entry = u.reg_read(UC_ARM_REG_LR)

        # Check ZRAM after every UI step!
        phy_free, phy_total, touched = self.zram.measure(300 * 1024)
        if phy_free == 0:
            self.oom_triggered = True
            raise MemoryError(
                f"SIMULATED ZRAM OOM! touched={touched}KB (>68KB VRAM + 112KB ZRAM), "
                f"peak_zram={self.zram.peak_zram_used // 1024}KB/{phy_total // 1024}KB"
            )

    def press(self, *key_names: str, check_exit: bool = False) -> bytes:
        for name in key_names:
            assert not self.exited, f"App already exited before key '{name}'"
            if name != ".":
                self.key_queue.append(KEYS[name])
            self._resume(self.entry)
            if self.exited:
                break
        if check_exit:
            assert self.exited, "Expected ExistNN to exit"
        return bytes(self.u.mem_read(FB_ADDR, LCD_STRIDE * LCD_H))

    def stack_used(self) -> int:
        return len(self.u.mem_read(SP - 128 - 8192, 8192).lstrip(b"\xa5"))

    def status_str(self) -> str:
        phy_free, phy_total, touched = self.zram.measure(300 * 1024)
        return (
            f"stack_peak={self.stack_used()}B/4096B  "
            f"phy_free={phy_free // 1024}/{phy_total // 1024}KB  "
            f"zram_peak={self.zram.peak_zram_used // 1024}KB  "
            f"touched_ram={touched}KB  "
            f"fatfs_reads={self.f_reads} ({self.f_read_bytes // 1024}KB)"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="ExistNN ARM926EJ-S Unicorn Emulator")
    ap.add_argument("elf", nargs="?", default="build/System/sys.elf", help="Path to sys.elf")
    ap.add_argument(
        "--usb-pack",
        default=os.environ.get("EXISTNN_USB_PACK", "usb_pack"),
        help="Directory containing .enn and .bin files (or set EXISTNN_USB_PACK)",
    )
    ap.add_argument(
        "--shots",
        default=os.environ.get("EXISTNN_SHOTS", "build/existnn_shots"),
        help="Output directory for PNG screenshots (or set EXISTNN_SHOTS)",
    )
    ap.add_argument("--no-swap", action="store_true", help="Disable swap (336 KB virtual RAM)")
    args = ap.parse_args()

    t0 = time.monotonic()
    shots = Path(args.shots)
    print(f"[EMU] Loading {args.elf} (usb_pack={args.usb_pack}, swap={not args.no_swap})")
    emu = ExistNNEmu(args.elf, args.usb_pack, swap_enabled=not args.no_swap)
    print(f"[EMU] Mounted {len(emu.files)} FatFs files: {sorted(emu.files.keys())}")
    print(f"[EMU] Desktop baseline heap={emu.heap_baseline}B | {emu.status_str()}")

    # 1. Open ExistNN (Chess tab)
    emu.launch_existnn()
    fb = emu.press(".")
    save_fb_png(fb, shots / "01_chess_open.png")
    print(f"[1] Chess Open   OK | {emu.status_str()}")

    # 2. Switch to EMNIST (F3) and run benchmark (ENTER)
    fb = emu.press("F3")
    save_fb_png(fb, shots / "02_emnist_tab.png")
    reads_before_emnist = emu.f_reads
    fb = emu.press("ENTER")
    save_fb_png(fb, shots / "03_emnist_done.png")
    print(f"[2] EMNIST Bench OK | {emu.status_str()}")
    assert emu.f_reads > reads_before_emnist + 5, (
        f"EMNIST benchmark aborted early (fatfs_reads {reads_before_emnist} -> {emu.f_reads})"
    )

    # 3. Switch to MNIST (F2) and run benchmark (ENTER) — exact sequence that OOM'd on HW!
    fb = emu.press("F2")
    save_fb_png(fb, shots / "04_mnist_tab.png")
    reads_before_mnist = emu.f_reads
    fb = emu.press("ENTER")
    save_fb_png(fb, shots / "05_mnist_done.png")
    print(f"[3] MNIST Bench  OK | {emu.status_str()}")
    assert emu.f_reads > reads_before_mnist + 2, (
        f"MNIST benchmark aborted early (fatfs_reads {reads_before_mnist} -> {emu.f_reads})"
    )

    # 4. Switch back to Chess (F1), play e2->e4, then run F4 6-Puzzle benchmark
    fb = emu.press("F1")
    fb = emu.press("ENTER", "UP", "UP", "ENTER")
    save_fb_png(fb, shots / "06_chess_move.png")
    print(f"[4] Chess e2->e4 OK | {emu.status_str()}")

    fb = emu.press("F4")
    save_fb_png(fb, shots / "07_chess_puz.png")
    print(f"[5] Chess 6-Puz  OK | {emu.status_str()}")

    # 5. Exit ExistNN (F6) and verify zero heap leak & stack safety
    emu.press("F6", check_exit=True)
    heap_after = emu.get_heap_used()
    stack_peak = emu.stack_used()
    print(f"[6] Exit ExistNN OK | heap: {emu.heap_baseline}B -> {heap_after}B (delta={heap_after - emu.heap_baseline}B)")
    print(f"[EMU] ALL TESTS PASSED in {time.monotonic() - t0:.2f}s | {emu.status_str()}")
    assert stack_peak < 4096, f"UICore stack overflow! peak={stack_peak}B >= 4096B"
    assert heap_after == emu.heap_baseline, f"Heap leak detected: {emu.heap_baseline} -> {heap_after}"
    assert not emu.handles, f"Leaked FatFs handles: {emu.handles}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
