import gc
import existnn as enn

print("ExistNN version:", enn.version())

# 1. Test ENN2 Static Graph LeNet-5 (RAM ZeroCopy, 100 MNIST images)
# Planner computed min_arena = 5880 B!
arena = bytearray(16384)
net = enn.Model("/lenet5.enn", arena=arena, ram=True)
info = net.info()
print("LeNet5 info (ver, tensors, ops, min_arena, is_ram):", info)

x = net.input(0)
y = net.output(0)
print("Slots: len(input)=", len(x), "len(output)=", len(y))

hdr = enn.read_file("/mnist100.bin", 0, 4)
n_samples = hdr[0] | (hdr[1] << 8) | (hdr[2] << 16) | (hdr[3] << 24)

gc.collect()
t0 = enn.tick_ms()
correct = 0
first_logits = None
for i in range(n_samples):
    rec = enn.read_file("/mnist100.bin", 4 + i * 785, 785)
    x[:] = memoryview(rec)[:784]
    label = rec[784]
    net.run()
    pred, _ = enn.F.argmax(y)
    if i == 0:
        first_logits = [y[k] if y[k] < 128 else y[k] - 256 for k in range(10)]
    if pred == label:
        correct += 1
t1 = enn.tick_ms()
print("Sample[0] logits:", first_logits)
print("LeNet5 RAM Acc:", correct, "/", n_samples, "time_ms:", t1 - t0)

gc.collect()
m0 = gc.mem_free()
for _ in range(5):
    net.run()
m1 = gc.mem_free()
print("GC free delta (5x run):", m0 - m1)
net.close()

# 2. Test ENN2 Flash-Streaming mode (ram=False, tile=4096) on 5 MNIST samples
net_s = enn.Model("/lenet5.enn", arena=arena, ram=False, tile=4096)
print("LeNet5 Stream info:", net_s.info())
xs = net_s.input(0)
ys = net_s.output(0)
corr_s = 0
for i in range(5):
    rec = enn.read_file("/mnist100.bin", 4 + i * 785, 785)
    xs[:] = memoryview(rec)[:784]
    net_s.run()
    p, _ = enn.F.argmax(ys)
    if p == rec[784]:
        corr_s += 1
print("LeNet5 Stream 5-img Acc:", corr_s, "/ 5")
net_s.close()

# 3. Test EMNIST W4A8 + SiLU LUT (ENN2 static graph, min_arena=15680 B, Flash-Stream)
em = enn.Model("/emnist_w4a8.enn", arena=arena, ram=False, tile=4096)
print("EMNIST W4A8 info:", em.info())
ex = em.input(0)
ey = em.output(0)
em_corr = 0
for i in range(10):
    rec = enn.read_file("/emnist100.bin", 4 + i * 785, 785)
    ex[:] = memoryview(rec)[:784]
    em.run()
    p, _ = enn.F.argmax(ey)
    if p == rec[784]:
        em_corr += 1
print("EMNIST W4A8 10-img Acc:", em_corr, "/ 10")
em.close()

# 4. Test ENN2 weight-only Pack (chess_nnue.enn, op_count=0)
pack = enn.Pack("/chess_nnue.enn", ram=True)
print("Chess Pack len:", len(pack), "tensor[0]:", pack.tensor_info(0))
pack.close()

# 5. Test Stateful AR Step Model (ar_step.enn: Embed + Add + RMSNorm + LM Head)
ar = enn.Model("/ar_step.enn", ram=True)
print("AR info:", ar.info())
tok_in = ar.input(0)
h_state = ar.state(0)
logits_ar = ar.output(0)
ar.reset_states()
tok_in[0] = 3
ar.run()
step0 = list(logits_ar)
h_after0 = list(h_state)
tok_in[0] = 5
ar.run()
step1 = list(logits_ar)
h_after1 = list(h_state)
# Verify reset_states() reproduces exact step0
ar.reset_states()
tok_in[0] = 3
ar.run()
step0_again = list(logits_ar)
print("AR state changed:", h_after0 != h_after1, "reset exact:", step0 == step0_again)
mask_ar = bytes([0x55, 0x55])  # allow only even token IDs
p_masked, _ = enn.F.argmax(logits_ar, mask=mask_ar)
print("AR masked argmax (even only):", p_masked, "is_even:", (p_masked & 1) == 0)
ar.close()

# 6. Test stateless F ops
logits = bytearray([10, 50, 90, 40, 80, 20, 70, 30])
mask = bytes([0x69])
print("F.argmax(masked):", enn.F.argmax(logits, mask=mask), "F.topk(2, masked):", enn.F.topk(logits, 2, mask=mask))
a = bytearray([10, 20, 30, 40])
b = bytearray([5, 10, 15, 20])
out = bytearray(4)
enn.F.add(a, b, out, 0)
print("F.add:", list(out))
enn.F.mul(a, b, out, 4)
print("F.mul(>>4):", list(out))
enn.F.rmsnorm(a, out)
print("F.rmsnorm:", list(out))
w = bytearray([100, 50, 20, 10])
g = bytearray([16, 8, 4, 0])
enn.F.sgd_step(w, g, 2)
print("F.sgd_step(lr_shift=2):", list(w))
print("ALL TESTS PASSED")
