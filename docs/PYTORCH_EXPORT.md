# Exporting PyTorch Models to ExistNN (`ENN2`)

`tools/export_pytorch.py` converts trained PyTorch `nn.Module` networks into 4-byte aligned `ENN2` binaries (static computation graphs or weight-only packs) and an optional C metadata header (`*_meta.h`) using Post-Training Quantization (PTQ).

## 1. What the Exporter Handles Automatically

| Feature | PyTorch Side | ExistNN `ENN2` Output |
| :--- | :--- | :--- |
| **BatchNorm Folding** | `Conv2d -> BatchNorm2d`, `Linear -> BatchNorm1d` | Folded algebraically into weights and biases (zero runtime cost) |
| **Conv2D Layout** | `OIHW` weights, `NCHW` activations | Transposed to `OHWI` with 4-byte row padding (`NHWC` activations) |
| **Flatten Bridge** | `Conv2d/MaxPool2d -> Flatten -> Linear` | First `Linear` columns automatically permuted from `CHW` to `HWC` order |
| **Fused ReLU / ReLU6** | `nn.ReLU`, `nn.ReLU6` | Stored in `q_tensor_t.act_min / act_max` (0 extra pass, 0 branches) |
| **Nonlinear LUTs** | `nn.SiLU`, `nn.Sigmoid`, `nn.Tanh`, `nn.GELU` | Unclamped `[-128, 127]` + embedded 256-byte bit-exact Q16.16 LUT ops |
| **LeakyReLU** | `nn.LeakyReLU(negative_slope)` | Nearest power-of-two `neg_shift` (`Q_OP_LEAKY_RELU`) |
| **Embedding & RMSNorm** | `nn.Embedding`, `nn.RMSNorm` | `Q_OP_EMBED` (contiguous rows) and `Q_OP_RMSNORM` |
| **Mixed Precision** | `w4_layers={"fc1"}` or `w4_min_params=65536` | Per-channel `Q_DTYPE_I8` (W8A8) + grouped `Q_DTYPE_I4` (W4A8, `group_size=32`) |
| **Static Arena Planning** | Automatic interval-graph coloring | `min_arena_bytes` + optional compile-time `budget_bytes` enforcement |

## 2. Quickstart Example

```python
import torch
import torch.nn as nn
from tools.export_pytorch import export_pytorch_model


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.bn1   = nn.BatchNorm2d(16)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.bn2   = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU()

        self.flat  = nn.Flatten()
        self.fc1   = nn.Linear(32 * 7 * 7, 128)  # 1568 % 32 == 0 -> eligible for W4A8
        self.silu  = nn.SiLU()
        self.fc2   = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.relu2(self.bn2(self.conv2(x)))
        x = self.silu(self.fc1(self.flat(x)))
        return self.fc2(x)


model = TinyCNN()
# ... train model or load state_dict ...

# Calibration batch in standard PyTorch NCHW float32 layout (e.g. [0, 1] images)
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

## 3. Running the Exported Model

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
q_model_t model;
q_model_load(&model, &ctx, arena, sizeof(arena));
/* copy input into q_model_input_ptr(&model, 0), then: */
q_model_run(&model);
int pred = q_argmax_i8(q_model_output_ptr(&model, 0), 10);
```

## 4. Inspecting Any `.enn` File

No PyTorch installation is required to inspect an existing `.enn` binary:

```bash
python3 tools/export_enn.py inspect examples/lenet_mnist/lenet5.enn
```

## 5. Constraints & Tips

1. **Use `nn.Module` activations instead of `F.relu()`**: Forward hooks trace `nn.ReLU`, `nn.ReLU6`, `nn.SiLU`, `nn.Sigmoid`, `nn.Tanh`, `nn.GELU`, and `nn.LeakyReLU` modules. Replace functional calls (`F.relu(x)`) with dedicated module attributes (`self.relu1 = nn.ReLU()`) so activation fusion and calibration capture them accurately.
2. **Conv2D constraints**: `groups == 1`, `dilation == (1, 1)`, and symmetric `stride` / `padding` are supported.
3. **W4A8 constraint**: `Q_DTYPE_I4` applies to `nn.Linear` layers whose `in_features` is a multiple of 32.
4. **Input preprocessing**: Pass 2D inputs in **NHWC** (`[H, W, C]`) layout quantized with `round(x_float / input_scale)` clamped to `[-128, 127]`. For `[0, 1]` grayscale images, `input_scale = 1.0 / 127.0` maps directly to `uint8_pixel >> 1`.
