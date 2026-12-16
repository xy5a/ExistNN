"""ExistOS v3 MicroPython demo: stories260K (260K W8A8, max_seq=256).

Memory layout on HP 39gII:
  - Weights (294 KiB): streamed from NAND Flash (ram=False, tile=8192)
  - Activation arena (584 B) + KV-cache (80 KiB) = 80.57 KiB <= 96 KiB:
    packed into a single physical SRAM Scratchpad acquisition (zero ZRAM).
"""

import gc
import existnn as enn

# Pre-encoded "Once upon a time, there was a little girl named Lily."
PROMPT = [1, 441, 416, 331, 407, 261, 378, 432, 383, 286, 261, 376, 298, 315, 421, 395, 317, 426]
GEN_STEPS = 32


def decode_ids(ids):
    raw = enn.read_file("/tok512.bin")
    out = []
    for t in ids:
        if t in (0, 1, 2):
            continue
        off = 4
        for _ in range(t):
            slen = raw[off + 4] | (raw[off + 5] << 8)
            off += 8 + slen
        slen = raw[off + 4] | (raw[off + 5] << 8)
        off += 8
        s = ""
        for k in range(slen):
            s += chr(raw[off + k])
        out.append(s)
    return "".join(out)


print("ExistNN", enn.version(), "stories260K")
gc.collect()
net = enn.Model("/stories260k.enn", ram=False, tile=8192)
print("info:", net.info())

tok_in = net.input(0)
pos_in = net.input(1)
out = net.output(0)
net.reset_states()

gen = []
cur = 0
n_p = len(PROMPT)
t0 = enn.tick_ms()
for p in range(n_p + GEN_STEPS - 1):
    cur = PROMPT[p] if p < n_p else cur
    tok_in[0] = cur & 0xFF
    tok_in[1] = (cur >> 8) & 0xFF
    pos_in[0] = p & 0xFF
    pos_in[1] = (p >> 8) & 0xFF
    net.run()
    best, _ = enn.F.argmax(out)
    if p >= n_p - 1:
        cur = best
        gen.append(cur)
        if cur == 2:
            break

dt = enn.tick_ms() - t0
n_tot = n_p + len(gen) - 1
net.close()
gc.collect()
print("toks:", n_tot, "time:", dt, "ms", "avg:", dt // n_tot, "ms/tok")
print(decode_ids(PROMPT) + decode_ids(gen))
print("DONE")
