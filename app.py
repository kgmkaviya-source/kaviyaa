import numpy as np

X = np.array([[2, 9], [1, 5], [3, 6]], dtype=float) / [[3, 9]]
y = np.array([[92], [86], [89]], dtype=float) / 100

W1, W2 = np.random.randn(2, 3), np.random.randn(3, 1)
sig = lambda x: 1 / (1 + np.exp(-x))
dsig = lambda x: x * (1 - x)

for i in range(1000):
    z1 = sig(X @ W1)
    o = sig(z1 @ W2)
    if i % 100 == 0:
        print(f"\nInput:\n{X}\nActual:\n{y}\nPredicted:\n{o}\nLoss:\n{np.mean((y - o)**2)}")
    dW2 = z1.T @ ((y - o) * dsig(o))
    dW1 = X.T @ (((y - o) * dsig(o)) @ W2.T * dsig(z1))
    W2 += dW2
    W1 += dW1
