# CSC4851/6851 – MNIST Classification Course Project

## Overview

This project implements **Task 1 (MLP)** and **Task 2 (CNN)** for MNIST digit
classification entirely from scratch using only **NumPy** — no `torch.nn`,
no `tf.keras`, no pre-built neural-network layers of any kind.

---

## File Structure

```
├── task1_mlp.py       ← Task 1: 2-layer MLP (NumPy only)
├── task2_cnn.py       ← Task 2: 2-layer CNN (NumPy only)
├── read_MNIST.py      ← Provided dataloader (unchanged)
└── README.md
```

---

## Requirements

```
pip install numpy torch torchvision
```

---

## Task 1 – MLP

### Architecture

```
Input (784)  →  FC(256) + Sigmoid  →  FC(10) + Softmax
```

| Component               | Implementation               |
|-------------------------|------------------------------|
| Forward propagation     | `MLP.forward()`              |
| Backward propagation    | `MLP.backward()`             |
| Train function          | `MLP.train()`                |
| Sigmoid activation      | `sigmoid()` / `sigmoid_deriv()` |
| Softmax activation      | `softmax()`                  |
| Cross-entropy loss      | `cross_entropy()`            |
| Main training/testing   | `main()`                     |

### Run

```bash
python task1_mlp.py
```

### Expected output (real MNIST, 30 epochs)

```
Epoch [ 1/30]  Loss: 0.38xx  Train Acc: xx.xx%
...
Epoch [30/30]  Loss: 0.00xx  Train Acc: 99.xx%

Test Accuracy: ~97-98%
```

---

## Task 2 – CNN

### Architecture

```
Input (28×28)  →  Conv(5×5, valid) + ReLU  →  Flatten(576)  →  FC(10) + Softmax
```

| Component               | Implementation               |
|-------------------------|------------------------------|
| Forward propagation     | `CNN.forward()` + `conv2d_forward()` |
| Backward propagation    | `CNN.backward()` + `conv2d_backward()` |
| Train function          | `CNN.train()`                |
| ReLU activation         | `relu()` / `relu_deriv()`   |
| Softmax activation      | `softmax()`                  |
| Cross-entropy loss      | `cross_entropy()`            |
| Main training/testing   | `main()`                     |

### Run

```bash
python task2_cnn.py
```

### Expected output (real MNIST, 30 epochs)

```
Epoch [ 1/30]  Loss: 1.10xx  Train Acc: xx.xx%
...
Epoch [30/30]  Loss: 0.01xx  Train Acc: 99.xx%

Test Accuracy: ~97-98%
```

> **Note:** The CNN conv loops are unvectorised (valid for a 1-kernel
> architecture); training will take longer than the MLP — expect ~10–20 min
> on CPU for the full 30 epochs.

---

## Key Implementation Details

### Forward Propagation (MLP)

```
z1   = X · W1 + b1        # linear transform
a1   = sigmoid(z1)         # hidden activations
z2   = a1 · W2 + b2        # second linear transform
pred = softmax(z2)         # output probabilities
```

### Backward Propagation (MLP) — chain rule derivation

```
∂L/∂z2 = (pred − one_hot(y)) / batch_size   ← softmax + cross-entropy combined
∂L/∂W2 = a1ᵀ · ∂L/∂z2
∂L/∂b2 = sum(∂L/∂z2, axis=0)
∂L/∂a1 = ∂L/∂z2 · W2ᵀ
∂L/∂z1 = ∂L/∂a1 ⊙ σ(z1)·(1−σ(z1))         ← sigmoid derivative
∂L/∂W1 = Xᵀ · ∂L/∂z1
∂L/∂b1 = sum(∂L/∂z1, axis=0)
```

### Forward Propagation (CNN)

```
conv_pre  = conv2d(X, kernel) + b_conv   # valid 2-D convolution
conv_post = relu(conv_pre)               # ReLU feature maps
flat      = flatten(conv_post)           # (batch, 576)
pred      = softmax(flat · W_fc + b_fc)  # class probabilities
```

### Backward Propagation (CNN) — chain rule derivation

```
∂L/∂z_fc     = (pred − one_hot) / batch            ← softmax + CE
∂L/∂W_fc     = flatᵀ · ∂L/∂z_fc
∂L/∂flat     = ∂L/∂z_fc · W_fcᵀ
∂L/∂conv_pre = reshape(∂L/∂flat) ⊙ relu_deriv(conv_pre)
∂L/∂kernel   = conv2d_backward(X, ∂L/∂conv_pre)    ← correlation
```

---

## Constraints Satisfied

- [x] No `torch.nn`, `tf.keras`, or any deep learning layers
- [x] NumPy-only model implementation
- [x] Batch-based training (batch size = 128)
- [x] Gradients averaged over batch
- [x] Gaussian weight initialisation; zero bias initialisation
- [x] Maximum 30 training epochs
- [x] Uses provided `load_data()` dataloader
- [x] Prints test accuracy using unified evaluation code
