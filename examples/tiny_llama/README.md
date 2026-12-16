# Tiny Llama2 on ExistNN (ENN2)

This example converts a `llama2.c` FP32 checkpoint (such as `karpathy/tinyllamas` `stories260K` or `stories15M`) into a standalone **ExistNN v2 (`ENN2`)** static graph using:

- **RoPE** (`Q_OP_ROPE`), **KV-Cache write** (`Q_OP_KV_WRITE`), and **GQA/MHA Attention** (`Q_OP_ATTN`)
- **RMSNorm gamma folding** into downstream linear weights (zero extra norm weight tensors)
- **W8A8 (`--dtype i8`)** or **mixed W4A8 (`--dtype i4`, Q4_0 group-32)** quantization
- **Two-tier KV-cache placement** on ExistOS v3:
  - When `arena + kv_cache <= 96 KiB`, both are packed into a single physical SRAM Scratchpad acquisition (zero ZRAM traffic).
  - When `arena + kv_cache > 96 KiB`, the hot activation `arena` stays in the 96 KiB physical SRAM Scratchpad while `kv_cache` spills automatically to ZRAM/Swap.

## 1. Export a Checkpoint

Download `stories260K.bin` and `tok512.bin` (or `stories15M.bin`) from [`karpathy/tinyllamas`](https://huggingface.co/karpathy/tinyllamas), then run:

```bash
# stories260K (W8A8, ~294 KiB .enn, SRAM-packed arena + KV <= 96 KiB)
python3 examples/tiny_llama/export_llama2c.py \
    --ckpt /tmp/stories260K.bin \
    --tok /tmp/tok512.bin \
    --out /tmp/stories260k.enn \
    --max-seq 256 \
    --dtype i8

# stories15M (W4A8 Q4_0, ~18.7 MB .enn, SRAM arena + ZRAM-spilled KV)
python3 examples/tiny_llama/export_llama2c.py \
    --ckpt /tmp/stories15M.bin \
    --out /tmp/stories15m_w4a8.enn \
    --max-seq 256 \
    --dtype i4
```

## 2. Run on ExistOS v3 (MicroPython)

Copy the exported `.enn` file (and `tok512.bin` if decoding text) to the calculator filesystem, then run `run_mpy.py`:

```python
import run_mpy
ids, text = run_mpy.generate(
    model_path="/stories260k.enn",
    tok_path="/tok512.bin",
    steps=32,
)
print(text)
```

For `stories15m_w4a8.enn` without a 32K tokenizer file on-device, pass `tok_path=None` to generate raw Llama-2 token IDs directly.
