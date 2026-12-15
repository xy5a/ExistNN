import os
import sys
import struct
from collections import defaultdict

expemu_dir = os.environ.get("EXPEMU_DIR", "")
if "--expemu" in sys.argv:
    idx = sys.argv.index("--expemu")
    expemu_dir = sys.argv[idx + 1]
    del sys.argv[idx:idx + 2]
if not expemu_dir or not os.path.isdir(expemu_dir):
    print(
        "Error: EXPEmulator path not configured.\n"
        "Set EXPEMU_DIR=/path/to/EXPEmulator/expemu or pass --expemu /path/to/EXPEmulator/expemu.",
        file=sys.stderr,
    )
    sys.exit(2)
sys.path.insert(0, os.path.abspath(expemu_dir))
from core import expemu
import unicorn
from unicorn import arm_const

STAGE_NAMES = {
    1: "Conv1 (28x28x1->6, 5x5)",
    2: "Pool1 (2x2)",
    3: "Conv2 (14x14x6->16, 5x5)",
    4: "Pool2 (2x2)",
    5: "FC1 (400->120)",
    6: "FC2 (120->84)",
    7: "FC3 (84->10)",
}

class HeadlessUI(expemu.UIInterface):
    def __init__(self): self.exited = False
    def fill_rect(self, x, y, w, h, c): pass
    def draw_text(self, text, x, y, bg, fg): pass
    def get_pixel(self, x, y) -> int: return 0
    def is_key_down(self, key_id) -> bool: return False
    def query_key_event(self): return None
    def app_quit(self):
        self.exited = True
        raise SystemExit(0)

def run_profile(exp_path, rootfs_path, hook_instructions=True):
    ui = HeadlessUI()
    emu = expemu.Emulator(ui, rootfs_path, exp_path, -1)

    state = {"stage": 0}
    inst_counts = defaultdict(int)
    smlabb_counts = defaultdict(int)
    ldrsb_counts = defaultdict(int)
    smull_counts = defaultdict(int)
    mla_counts = defaultdict(int)

    # Intercept LLAPI_SET_PERF_LEVEL (0xD7AA) via wrapper on do_llapi
    orig_do_llapi = emu.do_llapi
    def wrapped_do_llapi():
        swi_bytes = emu.emu.mem_read(emu.CurPC - 4, 4)
        swicode = int.from_bytes(swi_bytes, "little") & 0xFFFFFF
        if swicode == 0xD7AA:
            state["stage"] = emu.emu.reg_read(arm_const.UC_ARM_REG_R0)
            return True
        return orig_do_llapi()
    emu.do_llapi = wrapped_do_llapi

    if hook_instructions:
        # Read ROM once into Python bytes for fast opcode decoding
        rom_bytes = bytes(emu.emu.mem_read(emu.EXP_ROM_ADDR, emu.exp_size))
        rom_base = emu.EXP_ROM_ADDR
        rom_end = rom_base + len(rom_bytes)

        def hook_code(uc, address, size, user_data):
            st = state["stage"]
            if st == 0:
                return
            inst_counts[st] += 1
            if rom_base <= address <= rom_end - 4:
                off = address - rom_base
                word = struct.unpack_from("<I", rom_bytes, off)[0]
                # ARMv5TE SMLAxy: bits[27:20] == 0x10, bits[7] == 1, bits[4] == 0
                op27_20 = (word >> 20) & 0xFF
                if op27_20 == 0x10 and (word & 0x90) == 0x80:
                    smlabb_counts[st] += 1
                # LDRSB: bits[27:25] == 000, bit[20] == 1, bits[7:4] == 1101 (0xD)
                elif ((word >> 25) & 0x7) == 0 and (word & (1 << 20)) and ((word >> 4) & 0xF) == 0xD:
                    ldrsb_counts[st] += 1
                # SMULL/SMLAL: bits[27:22] == 000011, bits[7:4] == 1001
                elif ((word >> 22) & 0x3F) == 0x03 and ((word >> 4) & 0xF) == 0x9:
                    smull_counts[st] += 1
                # MUL/MLA: bits[27:22] == 000000, bits[7:4] == 1001
                elif ((word >> 22) & 0x3F) == 0x00 and ((word >> 4) & 0xF) == 0x9:
                    mla_counts[st] += 1

        emu.emu.hook_add(unicorn.UC_HOOK_CODE, hook_code)

    try:
        emu.emu_thread()
    except SystemExit:
        pass

    if hook_instructions:
        total_inst = sum(inst_counts.values())
        total_smla = sum(smlabb_counts.values())
        total_ldrsb = sum(ldrsb_counts.values())
        total_smull = sum(smull_counts.values())
        total_mla = sum(mla_counts.values())
        print(f"\n--- Exact ARM926EJ-S Dynamic Instruction Profile ({os.path.basename(exp_path)}) ---")
        print(f"{'Layer':<26} | {'Insts':>10} | {'Share':>6} | {'SMLAxy':>8} | {'LDRSB':>8} | {'SMULL':>6} | {'MLA':>6}")
        for st in range(1, 8):
            ic = inst_counts[st]
            pct = (ic / total_inst * 100.0) if total_inst else 0.0
            print(f"{STAGE_NAMES[st]:<26} | {ic:>10,d} | {pct:>5.1f}% | {smlabb_counts[st]:>8,d} | {ldrsb_counts[st]:>8,d} | {smull_counts[st]:>6,d} | {mla_counts[st]:>6,d}")
        print(f"{'TOTAL':<26} | {total_inst:>10,d} | 100.0% | {total_smla:>8,d} | {total_ldrsb:>8,d} | {total_smull:>6,d} | {total_mla:>6,d}")
        # Estimate ARM926EJ-S latency at 80 MHz and 392 MHz (CPI ~ 1.35 on D-cache hit)
        cpi = 1.35
        cycles = total_inst * cpi
        ms_80  = cycles / (80e6) * 1e3
        ms_392 = cycles / (392e6) * 1e3
        print(f"Estimated Compute @ CPI={cpi:.2f}: {ms_392:.2f} ms @ 392 MHz | {ms_80:.2f} ms @ 80 MHz")

if __name__ == "__main__":
    mode = sys.argv[1]
    exp_path = sys.argv[2]
    rootfs = sys.argv[3]
    run_profile(exp_path, rootfs, hook_instructions=(mode == "profile"))
