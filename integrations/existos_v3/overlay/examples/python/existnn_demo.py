import existnn as enn

print("ExistNN", enn.version())

# 1. Run ENN2 static graph LeNet-5 (auto-uses 96KB SRAM scratchpad on v3)
net = enn.Model("/lenet5.enn", ram=True)
print("Model:", net.info())
x = net.input(0)
y = net.output(0)

# Test on first 5 MNIST images from /mnist100.bin
corr = 0
for i in range(5):
    rec = enn.read_file("/mnist100.bin", 4 + i * 785, 785)
    x[:] = memoryview(rec)[:784]
    net.run()
    pred, score = enn.F.argmax(y)
    if pred == rec[784]:
        corr += 1
print("MNIST 5-img acc:", corr, "/ 5")
net.close()

# 2. Inspect weight-only ENN2 Pack (/chess_nnue.enn)
pk = enn.Pack("/chess_nnue.enn", ram=True)
print("Chess Pack tensors:", len(pk), pk.tensor_info(0))
pk.close()
