# Exporting PyTorch Models to ExistNN (`.enn` v1)

`tools/export_pytorch.py` converts trained PyTorch `nn.Module` networks into 4-byte aligned `.enn` v1 binaries and an optional C metadata header (`*_meta.h`) using Post-Training Quantization (PTQ).

---

## 1. What the Exporter Handles Automatically

| Feature | PyTorch Side | ExistNN `.enn` v1 Output |
| :--- | :--- | :--- |
| **BatchNorm Folding** | `Conv2d -> BatchNorm2d`, `Linear -> BatchNorm1d` | Folded algebraically into weights and biases (zero runtime cost) |
| **Conv2D Layout** | `OIHW` weights, `NCHW` activations | Transposed to `OHWI` with 4-byte row padding (`NHWC` activations) |
| **Flatten Bridge** | `Conv2d/MaxPool2d -> Flatten -> Linear` | First `Linear` columns automatically permuted from `CHW` to `HWC` order |
| **Fused ReLU / ReLU6** | `nn.ReLU`, `nn.ReLU6` | Stored in `q_tensor_t.act_min / act_max` (0 extra pass, 0 branches) |
| **Nonlinear LUTs** | `nn.SiLU`, `nn.Sigmoid`, `nn.Tanh`, `nn.GELU` | Unclamped `[-128, 127]` + Q16.16 scale `#define`s for `q_lut_init_*()` |
| **LeakyReLU** | `nn.LeakyReLU(negative_slope)` | Nearest power-of-two `neg_shift` `#define` for `q_leaky_relu_i8()` |
| **Mixed Precision** | `w4_layers={"fc1"}` or `w4_min_params=65536` | Per-channel `Q_DTYPE_I8` (W8A8) + grouped `Q_DTYPE_I4` (W4A8, `group_size=32`) |

---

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
    percentile=99.95,
)
```

---

## 3. Running the Exported Model in ExistNN C

Include the generated `tiny_cnn_meta.h` and wire up the layers in order:

```c
#include "exist_nn.h"
#include "tiny_cnn_meta.h"

static int8_t g_silu_lut[256];

void init_luts(void) {
    q_lut_init_silu(g_silu_lut,
                    TINY_FC1_SILU_IN_SCALE_Q16, 0,
                    TINY_FC1_SILU_OUT_SCALE_Q16, 0);
}

void forward(q_ctx_t *ctx, const q_tensor_t *t,
             const int8_t *in_nhwc, int8_t *logits_out,
             int8_t *buf_a, int8_t *buf_b) {
    /* Conv1 (BN folded + ReLU fused) -> MaxPool 2x2 */
    q_conv2d_stream(ctx, &t[TINY_CONV1_W], &t[TINY_CONV1_B], in_nhwc, 28, 28, buf_a, 1, 1);
    q_maxpool2x2_nhwc(buf_a, 28, 28, 16, buf_b);

    /* Conv2 (BN folded + ReLU fused, stride=2, pad=1) */
    q_conv2d_stream(ctx, &t[TINY_CONV2_W], &t[TINY_CONV2_B], buf_b, 14, 14, buf_a, 2, 1);

    /* FC1 (W4A8, CHW->HWC already permuted) + SiLU LUT */
    q_linear_stream(ctx, &t[TINY_FC1_W], &t[TINY_FC1_B], buf_a, buf_b);
    q_lut_apply(buf_b, 128, g_silu_lut);

    /* FC2 (logits) */
    q_linear_stream(ctx, &t[TINY_FC2_W], &t[TINY_FC2_B], buf_b, logits_out);
}
```

---

## 4. Inspecting Any `.enn` File

No PyTorch installation is required to inspect an existing `.enn` binary:

```bash
python3 tools/export_pytorch.py inspect examples/lenet_mnist/lenet5.enn
```

---

## 5. Constraints & Tips

1. **Use `nn.Module` activations instead of `F.relu()`**: Forward hooks trace `nn.ReLU`, `nn.ReLU6`, `nn.SiLU`, `nn.Sigmoid`, `nn.Tanh`, `nn.GELU`, and `nn.LeakyReLU` modules. Replace functional calls (`F.relu(x)`) with dedicated module attributes (`self.relu1 = nn.ReLU()`) so activation fusion and calibration capture them accurately.
2. **Conv2D constraints**: `groups == 1`, `dilation == (1, 1)`, and symmetric `stride` / `padding` are supported in `.enn` v1.
3. **W4A8 constraint**: `Q_DTYPE_I4` applies to `nn.Linear` layers whose `in_features` is a multiple of 32.
4. **Input preprocessing**: In C, pass 2D inputs in **NHWC** (`[H, W, C]`) layout quantized with `round(x_float / input_scale)` clamped to `[-128, 127]`. For `[0, 1]` grayscale images, `input_scale = 1.0 / 127.0` maps directly to `uint8_pixel >> 1`.
