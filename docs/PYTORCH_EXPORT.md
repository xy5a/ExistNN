# Exporting PyTorch Models to ExistNN (`ENN2`)

`tools/export_pytorch.py` converts trained PyTorch `nn.Module` networks into 4-byte aligned `ENN2` binaries (static computation graphs or weight-only packs) and an optional C metadata header (`*_meta.h`) using `torch.fx` DAG tracing and Post-Training Quantization (PTQ).

## 1. What the Exporter Handles Automatically

| Feature | PyTorch Side | ExistNN `ENN2` Output |
| :--- | :--- | :--- |
| **DAG & Residual Add** | `x + y`, `torch.add`, `x.add(y)` | `Q_OP_ADD` with automatic scale alignment (`rshift=0/1` or 256B rescale LUT) |
| **Elementwise Mul / SwiGLU** | `a * b`, `torch.mul`, `F.silu(w1(x)) * w3(x)` | `Q_OP_MUL` with auto-calibrated `rshift` |
| **RoPE & Causal KV-Attention** | `ExistRoPE`, `ExistKVCausalAttention`, `ExistCausalAttn` | Shared Q15 `Q_OP_ROPE` (interleaved & split-half) + `Q_SLOT_KV` + `Q_OP_KV_WRITE` + GQA/MHA `Q_OP_ATTN` |
| **BatchNorm Folding** | `Conv2d -> BatchNorm2d`, `Linear -> BatchNorm1d` | Folded algebraically into weights and biases (zero runtime cost) |
| **Conv2D Layout** | `OIHW` weights, `NCHW` activations | Transposed to `OHWI` with 4-byte row padding (`NHWC` activations) |
| **Flatten Bridge** | `Conv2d/MaxPool2d -> Flatten / view / reshape -> Linear` | First `Linear` columns automatically permuted from `CHW` to `HWC` order |
| **Fused ReLU / ReLU6** | `nn.ReLU`, `F.relu`, `nn.ReLU6`, `F.relu6` | Stored in `q_tensor_t.act_min / act_max` (0 extra pass, 0 branches) |
| **Nonlinear LUTs** | `nn.SiLU`/`F.silu`, `Sigmoid`, `Tanh`, `GELU` | Unclamped `[-128, 127]` + embedded 256-byte bit-exact Q16.16 LUT ops |
| **LeakyReLU** | `nn.LeakyReLU`, `F.leaky_relu` | Nearest power-of-two `neg_shift` (`Q_OP_LEAKY_RELU`) |
| **Embedding & RMSNorm** | `nn.Embedding`, `nn.RMSNorm`, `F.rms_norm` | `Q_OP_EMBED` (`uint8` for `vocab <= 256`, `uint16` for `> 256`) and `Q_OP_RMSNORM` |
| **Mixed Precision** | `w4_layers={"fc1"}` or `w4_min_params=65536` | Per-channel `Q_DTYPE_I8` (W8A8) + grouped `Q_DTYPE_I4` (W4A8, `group_size=32`) |
| **Static Arena Planning** | Automatic interval-graph coloring | `min_arena_bytes`, `kv_cache_bytes`, and optional `budget_bytes` enforcement |

## 2. Quickstart: Vision CNN

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from tools.export_pytorch import export_pytorch_model


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.bn1   = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.bn2   = nn.BatchNorm2d(32)
        self.fc1   = nn.Linear(32 * 7 * 7, 128)  # 1568 % 32 == 0 -> eligible for W4A8
        self.fc2   = nn.Linear(128, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2)
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.silu(self.fc1(torch.flatten(x, 1)))
        return self.fc2(x)


model = TinyCNN().eval()
x_calib = torch.rand(256, 1, 28, 28)

report = export_pytorch_model(
    model,
    calib_data=x_calib,
    out_enn="tiny_cnn.enn",
    out_header="tiny_cnn_meta.h",
    prefix="TINY",
    input_scale=1.0 / 127.0,   # matches (uint8_pixel >> 1) -> int8 [0..127]
    w4_layers={"fc1"},         # pack fc1 as 4-bit W4A8 (optional)
    budget_bytes=16384,        # verify planned SRAM arena fits budget
    percentile=99.95,
)
```

Pass `pack_only=True` when exporting a weight-only pack (`enn.Pack`) for custom evaluators such as incremental NNUE.

## 3. Quickstart: Autoregressive Transformer (RoPE + GQA KV-Cache + SwiGLU)

Use `ExistCausalAttn` (or compose `ExistRoPE` + `ExistKVCausalAttention` directly) so `torch.fx` lowers RoPE, KV-cache writes, and causal GQA/MHA attention into `Q_OP_ROPE`, `Q_SLOT_KV`, `Q_OP_KV_WRITE`, and `Q_OP_ATTN`:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from tools.export_pytorch import ExistCausalAttn, export_pytorch_model


class TinyTransformerLM(nn.Module):
    def __init__(self, vocab=512, dim=64, n_heads=4, n_kv_heads=2, max_seq=128):
        super().__init__()
        self.emb  = nn.Embedding(vocab, dim)
        self.n1   = nn.RMSNorm(dim)
        self.attn = ExistCausalAttn(dim, n_heads, n_kv_heads, max_seq=max_seq)
        self.n2   = nn.RMSNorm(dim)
        self.w1   = nn.Linear(dim, dim * 2, bias=False)
        self.w3   = nn.Linear(dim, dim * 2, bias=False)
        self.w2   = nn.Linear(dim * 2, dim, bias=False)
        self.nf   = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, tok, pos):
        x = self.emb(tok)
        x = x + self.attn(self.n1(x), pos)
        h = self.n2(x)
        x = x + self.w2(F.silu(self.w1(h)) * self.w3(h))
        return self.head(self.nf(x))


model = TinyTransformerLM().eval()
# Multi-input calibration: list of (tok, pos) step tuples
calib_steps = [
    (torch.tensor([t], dtype=torch.long), torch.tensor([p], dtype=torch.long))
    for p, t in enumerate([1, 12, 45, 7, 23, 88])
]
report = export_pytorch_model(
    model,
    calib_data=calib_steps,
    out_enn="tiny_lm.enn",
    w4_min_params=2048,        # automatically pack large Linear layers as W4A8
)
```

For multi-input models (`forward(tok, pos)`), slot 0 receives `tok` (`uint8` if `vocab <= 256`, else `uint16`) and slot 1 receives `pos` (`uint16`). Call `m.reset_states()` (MicroPython) or `q_graph_reset_states()` (C) between sequences to clear the KV cache.

## 4. Running the Exported Model

### In MicroPython (`import existnn as enn`)
```python
import existnn as enn

m = enn.Model("/tiny_cnn.enn", ram=True)
inp = m.input(0)
# write 28*28 int8 pixels into inp...
m.run()
pred = enn.F.argmax(m.output(0))
```

### In Native C (`include/exist_nn_graph.h`)
```c
#include "exist_nn_graph.h"

static uint8_t arena[16384];
q_graph_t g;
/* load header + graph via q_ctx_init_ram & q_graph_load, then: */
const q_slot_t *in_s  = q_graph_find_slot(&g, Q_SLOT_INPUT, 0);
const q_slot_t *out_s = q_graph_find_slot(&g, Q_SLOT_OUTPUT, 0);
/* copy input into arena + in_s->arena_offset, then: */
q_graph_run(&g, arena, sizeof(arena), NULL, NULL);
int pred = q_argmax_i8((const int8_t *)(arena + out_s->arena_offset), 10);
```

## 5. Inspecting & Self-Testing

No PyTorch installation is required to inspect an existing `.enn` binary:

```bash
python3 tools/export_enn.py inspect examples/lenet_mnist/lenet5.enn
```

To run the built-in PyTorch exporter self-test (CNN + GQA/RoPE/KV-cache/SwiGLU Transformer):

```bash
python3 tools/export_pytorch.py self-test
```

## 6. Constraints & Tips

1. **Both `nn.Module` and `torch.nn.functional` are supported**: `torch.fx` traces both module activations (`nn.ReLU`, `nn.SiLU`, `nn.GELU`, etc.) and functional calls (`F.relu`, `F.silu`, `F.gelu`, `F.max_pool2d`, `F.rms_norm`, `x + y`, `a * b`).
2. **Conv2D constraints**: `groups == 1`, `dilation == (1, 1)`, and symmetric `stride` / `padding` are supported.
3. **W4A8 constraint**: `Q_DTYPE_I4` applies to `nn.Linear` layers whose `in_features` is a multiple of 32.
4. **Input preprocessing**: Pass 2D inputs in **NHWC** (`[H, W, C]`) layout quantized with `round(x_float / input_scale)` clamped to `[-128, 127]`. For `[0, 1]` grayscale images, `input_scale = 1.0 / 127.0` maps directly to `uint8_pixel >> 1`.
