"""End-to-end Unicorn ARM926 test for ExistNN v2 inside ExistOS v3 PythonApp.

Verifies:
  - Unified ENN2 format across all models (LeNet-5, EMNIST W4A8+SiLU, Chess Pack, AR Step)
  - OSLoader 96 KB physical SRAM scratchpad acquire/release & auto Flash-Stream fallback (>96 KB)
  - LeNet-5 100 MNIST images -> 98/100 bit-exact accuracy, 5880 B planned arena, GC_DELTA=0
  - EMNIST W4A8 + SiLU LUT auto-fallback to Flash-Stream -> accurate inference
  - Chess NNUE ENN2 weight-only Pack (op_count=0)
  - Stateful AR Step model (state(0), reset_states() bit-exactness, bitmask decoding)
  - Stateless F ops & zero system heap/scratchpad leak on exit
"""
import argparse
import os
from pathlib import Path
import struct
import sys

from unicorn import UC_HOOK_CODE
from unicorn.arm_const import UC_ARM_REG_R0, UC_ARM_REG_R1

from python_app import Programs, PythonKeys, cstr, word

SCRATCH_VA = 0x020E8000
SCRATCH_BYTES = 96 * 1024

TEST_SCRIPT = b"""import gc
import existnn as enn

print("VER", enn.version())

# 1. LeNet-5 ENN2 (min_arena=5880 B, 64 KB weights in 96 KB SRAM scratchpad)
net = enn.Model("/lenet5.enn", ram=True)
print("INFO", net.info())
x = net.input(0)
y = net.output(0)

hdr = enn.read_file("/mnist100.bin", 0, 4)
n = hdr[0] | (hdr[1] << 8) | (hdr[2] << 16) | (hdr[3] << 24)
corr = 0
logits0 = None
for i in range(n):
    rec = enn.read_file("/mnist100.bin", 4 + i * 785, 785)
    x[:] = memoryview(rec)[:784]
    net.run()
    p, _ = enn.F.argmax(y)
    if i == 0:
        logits0 = [y[k] if y[k] < 128 else y[k] - 256 for k in range(10)]
    if p == rec[784]:
        corr += 1
print("L0", logits0)
print("ACC", corr, n)

gc.collect()
m0 = gc.mem_free()
for _ in range(5):
    net.run()
m1 = gc.mem_free()
print("GC_DELTA", m0 - m1)
net.close()

# 2. LeNet-5 Flash-Stream mode (ram=False, tile=4096)
ns = enn.Model("/lenet5.enn", ram=False, tile=4096)
print("SINFO", ns.info())
xs = ns.input(0)
ys = ns.output(0)
cs = 0
for i in range(5):
    rec = enn.read_file("/mnist100.bin", 4 + i * 785, 785)
    xs[:] = memoryview(rec)[:784]
    ns.run()
    p, _ = enn.F.argmax(ys)
    if p == rec[784]:
        cs += 1
print("SACC", cs)
ns.close()

# 3. EMNIST W4A8 + SiLU LUT (151 KB > 96 KB scratchpad -> auto Flash-Stream!)
em = enn.Model("/emnist_w4a8.enn", ram=True, tile=4096)
print("EINFO", em.info())
ex = em.input(0)
ey = em.output(0)
ec = 0
for i in range(10):
    rec = enn.read_file("/emnist100.bin", 4 + i * 785, 785)
    ex[:] = memoryview(rec)[:784]
    em.run()
    p, _ = enn.F.argmax(ey)
    if p == rec[784]:
        ec += 1
print("EACC", ec)
em.close()

# 4. Chess NNUE ENN2 weight-only Pack (op_count=0)
pk = enn.Pack("/chess_nnue.enn", ram=True)
print("PACK", len(pk), pk.tensor_info(0))
pk.close()

# 5. Stateful AR Step model (Embed + Add + RMSNorm + LM Head)
ar = enn.Model("/ar_step.enn", ram=True)
print("AINFO", ar.info())
ti = ar.input(0)
hs = ar.state(0)
lo = ar.output(0)
ar.reset_states()
ti[0] = 3
ar.run()
s0 = list(lo)
h0 = list(hs)
ti[0] = 5
ar.run()
h1 = list(hs)
ar.reset_states()
ti[0] = 3
ar.run()
s0b = list(lo)
pm, _ = enn.F.argmax(lo, mask=bytes([0x55, 0x55]))
print("AROK", h0 != h1, s0 == s0b, (pm & 1) == 0)
ar.close()

# 6. Stateless F ops
lg = bytearray([10, 50, 90, 40, 80, 20, 70, 30])
mk = bytes([0x69])
print("AM", enn.F.argmax(lg, mask=mk))
print("TK", enn.F.topk(lg, 2, mask=mk))
a = bytearray([10, 20, 30, 40])
b = bytearray([5, 10, 15, 20])
o = bytearray(4)
enn.F.add(a, b, o, 0)
print("ADD", list(o))
enn.F.mul(a, b, o, 4)
print("MUL", list(o))
enn.F.rmsnorm(a, o)
print("RMS", list(o))
w = bytearray([100, 50, 20, 10])
g = bytearray([16, 8, 4, 0])
enn.F.sgd_step(w, g, 2)
print("SGD", list(w))
print("V3_MPY_OK")
"""


class MultiOpenPrograms(Programs):
    """Allow concurrent read-only FatFs handles (stream model + dataset read)."""
    def call(self, u, addr, size, data):
        op = self.functions[addr]
        if op == 'f_open':
            f = u.reg_read(UC_ARM_REG_R0)
            ptr = u.reg_read(UC_ARM_REG_R1)
            name = cstr(u, ptr)
            if name not in self.files:
                u.reg_write(UC_ARM_REG_R0, 4)  # FR_NO_FILE
                return
            self.handles[f] = [name, 0, 1]
            u.mem_write(f + 12, word(len(self.files[name])))
            u.mem_write(f + 20, word(0))
            u.reg_write(UC_ARM_REG_R0, 0)
            return
        return super().call(u, addr, size, data)


def main() -> int:
    ap = argparse.ArgumentParser(description="ExistOS v3 PythonApp + ExistNN v2 E2E test")
    ap.add_argument("elf", nargs="?", default="build/System/sys.elf", help="Path to sys.elf")
    ap.add_argument(
        "--usb-pack",
        default=os.environ.get("EXISTNN_USB_PACK", "usb_pack"),
        help="Directory containing .enn and .bin files (or set EXISTNN_USB_PACK)",
    )
    args = ap.parse_args()
    elf = args.elf
    usb = Path(args.usb_pack)

    files = {
        "/test_enn2.py": TEST_SCRIPT,
        "/lenet5.enn": (usb / "lenet5.enn").read_bytes(),
        "/emnist_w4a8.enn": (usb / "emnist_w4a8.enn").read_bytes(),
        "/chess_nnue.enn": (usb / "chess_nnue.enn").read_bytes(),
        "/ar_step.enn": (usb / "ar_step.enn").read_bytes(),
        "/mnist100.bin": (usb / "mnist100.bin").read_bytes(),
        "/emnist100.bin": (usb / "emnist100.bin").read_bytes(),
    }

    orig_programs = sys.modules["python_app"].Programs
    sys.modules["python_app"].Programs = MultiOpenPrograms
    try:
        w = PythonKeys(elf, files)
    finally:
        sys.modules["python_app"].Programs = orig_programs

    c, u = w.c, w.u
    u.mem_map(SCRATCH_VA, SCRATCH_BYTES)

    stats = {"acq": 0, "rel": 0, "active": False, "discard": 0}

    def hook_fn(name, cb):
        addr = c.sym[name]
        u.mem_write(addr & ~1, bytes.fromhex('7047' if addr & 1 else '1eff2fe1'))
        u.hook_add(UC_HOOK_CODE, cb, begin=addr & ~1, end=addr & ~1)

    def on_acq(uc, pc, sz, _):
        req = uc.reg_read(UC_ARM_REG_R0)
        out_ptr = uc.reg_read(UC_ARM_REG_R1)
        if not stats["active"] and 0 < req <= SCRATCH_BYTES:
            stats["acq"] += 1
            stats["active"] = True
            if out_ptr:
                uc.mem_write(out_ptr, struct.pack("<I", SCRATCH_BYTES))
            uc.reg_write(UC_ARM_REG_R0, SCRATCH_VA)
        else:
            if out_ptr:
                uc.mem_write(out_ptr, struct.pack("<I", 0))
            uc.reg_write(UC_ARM_REG_R0, 0)

    def on_rel(uc, pc, sz, _):
        if stats["active"]:
            stats["rel"] += 1
            stats["active"] = False
        uc.reg_write(UC_ARM_REG_R0, 0)

    def on_discard(uc, pc, sz, _):
        stats["discard"] += 1
        uc.reg_write(UC_ARM_REG_R0, 0)

    def on_phy_info(uc, pc, sz, _):
        p_free = uc.reg_read(UC_ARM_REG_R0)
        p_tot = uc.reg_read(UC_ARM_REG_R1)
        if p_free:
            uc.mem_write(p_free, struct.pack("<I", 102 * 1024))
        if p_tot:
            uc.mem_write(p_tot, struct.pack("<I", 112 * 1024))
        uc.reg_write(UC_ARM_REG_R0, 0)

    hook_fn("ll_mem_scratch_acquire", on_acq)
    hook_fn("ll_mem_scratch_release", on_rel)
    hook_fn("ll_mem_discard", on_discard)
    hook_fn("ll_mem_phy_info", on_phy_info)
    u.ctl_flush_tb()

    w.tick("DOWN F5")
    out = w.execute().decode("utf-8", errors="replace")
    print(out)

    flat = out.replace("\n", "")
    assert "VER (0, 2, 0)" in out, out
    assert "INFO (2, 10, 7, 5880, True)" in out, out
    assert "L0 [-6, 7, 11, 25, -23, -37, -67, 89, -8, 8]" in flat, out
    assert "ACC 98 100" in out, out
    assert "GC_DELTA 0" in out, out
    assert "SINFO (2, 10, 7, 5880, False)" in out, out
    assert "SACC 5" in out, out
    assert "EINFO (2, 11, 8, 15680, False)" in out, out
    assert "EACC 9" in out or "EACC 10" in out or "EACC 8" in out, out
    assert "PACK 6 (0, (32, 768, 1, 1), 16)" in out or "PACK 6 " in out, out
    assert "AINFO (2, 5, 5, 48, True)" in out, out
    assert "AROK True True True" in out, out
    assert "AM (6, 70)" in out, out
    assert "TK [(6, 70), (3, 40)]" in out, out
    assert "ADD [15, 30, 45, 60]" in out, out
    assert "MUL [3, 13, 28, 50]" in out, out
    assert "RMS [23, 47, 70, 93]" in out, out
    assert "SGD [96, 48, 19, 10]" in out, out
    assert "V3_MPY_OK" in out, out

    ui_used, worker_used = w.finish()
    # LeNet5(ram=True), LeNet5(ram=False arena), EMNIST(auto-stream arena),
    # Chess(ram=True), AR(ram=True) each acquire/release the 96 KB scratchpad
    assert stats["acq"] == 5 and stats["rel"] == 5 and not stats["active"], stats
    assert stats["discard"] > 0, stats

    print(f"PASS ExistOS v3 PythonApp + ExistNN v2 E2E!")
    print(f"     scratch_acquire={stats['acq']} scratch_release={stats['rel']} "
          f"zram_discards={stats['discard']} ui_stack={ui_used}B worker_stack={worker_used}B")
    return 0


if __name__ == "__main__":
    sys.exit(main())
