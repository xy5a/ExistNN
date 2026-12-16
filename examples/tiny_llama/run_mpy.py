"""
Run a tiny Llama2 ENN2 model (e.g. stories260k.enn or stories15m_w4a8.enn)
on ExistOS v3 MicroPython.

Memory architecture:
  - Weights stay in NAND Flash and stream tile-by-tile (`ram=False, tile=8192`).
  - Hot activation arena runs in 96 KiB physical SRAM Scratchpad.
  - KV-cache is automatically packed into the same SRAM Scratchpad when
    `arena + kv_cache <= 96 KiB`, or spilled to ZRAM/Swap when larger.
"""

import gc
import existnn as enn


def decode_tokens(ids, raw_tok):
    """Decode llama2.c token IDs on-demand without building a full vocab list."""
    out = []
    for t in ids:
        if t in (0, 1, 2):
            continue
        off = 4  # skip max_token_length
        for _ in range(t):
            slen = raw_tok[off + 4] | (raw_tok[off + 5] << 8)
            off += 8 + slen
        slen = raw_tok[off + 4] | (raw_tok[off + 5] << 8)
        off += 8
        s = ""
        for k in range(slen):
            b = raw_tok[off + k]
            s += chr(b) if (32 <= b < 127 or b in (9, 10)) else "?"
        out.append(s)
    return "".join(out)


def generate(
    model_path="/stories260k.enn",
    tok_path="/tok512.bin",
    prompt_tokens=(1,),
    steps=32,
    tile=8192,
):
    gc.collect()
    net = enn.Model(model_path, ram=False, tile=tile)
    print("INFO:", net.info())

    tok_in = net.input(0)
    pos_in = net.input(1)
    out = net.output(0)
    net.reset_states()

    gen = []
    cur = prompt_tokens[0]
    n_prompt = len(prompt_tokens)
    for p in range(n_prompt + steps - 1):
        if p < n_prompt:
            cur = prompt_tokens[p]
        tok_in[0] = cur & 0xFF
        tok_in[1] = (cur >> 8) & 0xFF
        pos_in[0] = p & 0xFF
        pos_in[1] = (p >> 8) & 0xFF
        net.run()
        best, _ = enn.F.argmax(out)
        if p >= n_prompt - 1:
            cur = best
            gen.append(cur)
            if cur == 2:  # EOS
                break

    net.close()
    gc.collect()

    text = ""
    if tok_path is not None:
        raw_tok = enn.read_file(tok_path)
        text = decode_tokens(list(prompt_tokens) + gen, raw_tok)
    return gen, text


if __name__ == "__main__":
    ids, txt = generate()
    print("tokens:", ids)
    if txt:
        print("text:", txt)
