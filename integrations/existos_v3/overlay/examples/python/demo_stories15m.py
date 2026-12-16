"""ExistOS v3 MicroPython demo: stories15M (15.17M W4A8 Q4_0, max_seq=128).

Memory layout on HP 39gII:
  - Weights (17.86 MiB): streamed from NAND Flash (ram=False, tile=8192)
  - Activation arena (31.53 KiB): 96 KiB physical SRAM Scratchpad
  - KV-cache (432 KiB): spilled to ZRAM/Swap (EXT HEAP 2)
"""

import gc
import existnn as enn

STEPS = 4

print("ExistNN", enn.version(), "stories15M")
gc.collect()
t_load = enn.tick_ms()
net = enn.Model("/stories15m_w4a8_s128.enn", ram=False, tile=8192)
print("load:", enn.tick_ms() - t_load, "ms", net.info())

tok_in = net.input(0)
pos_in = net.input(1)
out = net.output(0)
net.reset_states()

tok = 1
gen = []
t_all = enn.tick_ms()
for p in range(STEPS):
    t0 = enn.tick_ms()
    tok_in[0] = tok & 0xFF
    tok_in[1] = (tok >> 8) & 0xFF
    pos_in[0] = p & 0xFF
    pos_in[1] = (p >> 8) & 0xFF
    net.run()
    best, val = enn.F.argmax(out)
    dt = enn.tick_ms() - t0
    gen.append(best)
    print("p=", p, "tok=", best, "v=", val, dt, "ms")
    tok = best

tot = enn.tick_ms() - t_all
print("avg:", tot // STEPS, "ms/tok")
print("ids:", gen)
net.close()
gc.collect()
print("DONE")
