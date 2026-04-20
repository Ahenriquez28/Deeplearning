"""
Task 2 – Manual CNN for MNIST Classification
CSC4851/6851 Course Project

Architecture:
    Input (1×28×28)
        → Conv Layer (1 kernel, kernel_size×kernel_size, valid) + ReLU
        → Flatten
        → FC Layer (10 neurons) + Softmax
"""

import numpy as np
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


# ──────────────────────────────────────────────────────────────────────────────
#  Activation & Loss helpers
# ──────────────────────────────────────────────────────────────────────────────

def relu(x):
    """ReLU activation: max(0, x)"""
    return np.maximum(0.0, x)


def relu_deriv(x):
    """Derivative of ReLU (sub-gradient; 0 at exactly 0)."""
    return (x > 0).astype(float)


def softmax(x):
    """Row-wise softmax with numerical stability."""
    shifted = x - x.max(axis=1, keepdims=True)
    exp_x   = np.exp(shifted)
    return exp_x / exp_x.sum(axis=1, keepdims=True)


def cross_entropy(pred, y_true):
    """Mean cross-entropy loss over batch."""
    batch_size  = len(y_true)
    pred_clipped = np.clip(pred, 1e-12, 1.0)
    return -np.sum(np.log(pred_clipped[np.arange(batch_size), y_true])) / batch_size


# ──────────────────────────────────────────────────────────────────────────────
#  2-D Convolution helpers
# ──────────────────────────────────────────────────────────────────────────────

def conv2d_forward(images: np.ndarray, kernel: np.ndarray, bias: float) -> np.ndarray:
    """
    Valid-mode 2-D convolution over a batch.

    Parameters
    ----------
    images : (batch, H, W)           single-channel input images
    kernel : (kH, kW)                one convolution kernel
    bias   : scalar                  kernel bias

    Returns
    -------
    feature_maps : (batch, H-kH+1, W-kW+1)  pre-activation feature maps
    """
    batch, H, W = images.shape
    kH, kW      = kernel.shape
    out_H       = H - kH + 1
    out_W       = W - kW + 1

    feature_maps = np.zeros((batch, out_H, out_W))
    for i in range(out_H):
        for j in range(out_W):
            patch = images[:, i:i+kH, j:j+kW]          # (batch, kH, kW)
            feature_maps[:, i, j] = (patch * kernel).sum(axis=(1, 2)) + bias

    return feature_maps


def conv2d_backward(images: np.ndarray,
                    kernel: np.ndarray,
                    d_feature: np.ndarray):
    """
    Backward pass through the valid-mode convolution.

    Parameters
    ----------
    images    : (batch, H, W)           original input images
    kernel    : (kH, kW)                current kernel weights
    d_feature : (batch, out_H, out_W)   gradient w.r.t. feature maps

    Returns
    -------
    d_kernel : (kH, kW)    gradient of loss w.r.t. kernel weights
    d_bias   : scalar      gradient of loss w.r.t. bias
    d_input  : (batch, H, W) gradient of loss w.r.t. input  (for deeper nets)
    """
    batch, H, W = images.shape
    kH, kW      = kernel.shape
    out_H, out_W = d_feature.shape[1], d_feature.shape[2]

    d_kernel = np.zeros_like(kernel)
    d_input  = np.zeros_like(images)

    for i in range(out_H):
        for j in range(out_W):
            patch = images[:, i:i+kH, j:j+kW]                  # (batch, kH, kW)
            dval  = d_feature[:, i, j][:, None, None]            # (batch, 1, 1)
            # accumulate gradient w.r.t. kernel (averaged over batch below)
            d_kernel += (patch * dval).sum(axis=0)
            # accumulate gradient w.r.t. input
            d_input[:, i:i+kH, j:j+kW] += kernel * dval

    d_kernel /= batch
    d_bias    = d_feature.mean()
    return d_kernel, d_bias, d_input


# ──────────────────────────────────────────────────────────────────────────────
#  Data loading  (provided helper, kept intact)
# ──────────────────────────────────────────────────────────────────────────────

def dataloader(train_dataset, test_dataset, batch_size=128):
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(dataset=test_dataset,  batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def load_data():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    train_dataset = torchvision.datasets.MNIST(
        root="./data/mnist", train=True,  download=True, transform=transform)
    test_dataset  = torchvision.datasets.MNIST(
        root="./data/mnist", train=False, download=True, transform=transform)
    print("Training samples:", len(train_dataset))
    print("Testing  samples:", len(test_dataset))
    return dataloader(train_dataset, test_dataset)


# ──────────────────────────────────────────────────────────────────────────────
#  CNN class
# ──────────────────────────────────────────────────────────────────────────────

class CNN:
    """
    2-layer CNN implemented entirely with NumPy.

    Layer 1 : Conv (1 kernel of kernel_size×kernel_size, valid) + ReLU
    Layer 2 : FC   (flattened conv output → 10) + Softmax
    """

    def __init__(self, kernel_size: int, lr: float):
        self.kernel_size = kernel_size
        self.lr          = lr

        # output spatial size after valid conv on 28×28
        self.conv_out_h = 28 - kernel_size + 1
        self.conv_out_w = 28 - kernel_size + 1
        self.fc_input   = self.conv_out_h * self.conv_out_w   # flattened size

        # ── Weight initialisation ─────────────────────────────────────────────
        scale_k  = np.sqrt(2.0 / (kernel_size * kernel_size))
        scale_fc = np.sqrt(2.0 / self.fc_input)

        self.kernel = np.random.randn(kernel_size, kernel_size) * scale_k
        self.b_conv = 0.0

        self.w_fc = np.random.randn(self.fc_input, 10) * scale_fc
        self.b_fc = np.zeros(10)

        # forward-pass cache (filled each call)
        self._images     = None   # raw (batch, 28, 28)
        self._conv_pre   = None   # pre-ReLU feature maps  (batch, oH, oW)
        self._conv_post  = None   # post-ReLU              (batch, oH, oW)
        self._flat       = None   # flattened              (batch, fc_input)

    # ------------------------------------------------------------------ forward
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward propagation.

        Parameters
        ----------
        x : (batch_size, 28, 28)  normalised pixel values

        Returns
        -------
        pred : (batch_size, 10)  class probabilities from softmax
        """
        self._images = x

        # ── Convolutional layer ───────────────────────────────────────────────
        conv_pre  = conv2d_forward(x, self.kernel, self.b_conv)  # (batch, oH, oW)
        conv_post = relu(conv_pre)                                 # (batch, oH, oW)

        self._conv_pre  = conv_pre
        self._conv_post = conv_post

        # ── Flatten & FC layer ────────────────────────────────────────────────
        flat = conv_post.reshape(x.shape[0], -1)                   # (batch, fc_input)
        z_fc = flat @ self.w_fc + self.b_fc                        # (batch, 10)
        pred = softmax(z_fc)                                        # (batch, 10)

        self._flat = flat
        return pred

    # ----------------------------------------------------------------- backward
    def backward(self, x: np.ndarray, y: np.ndarray, pred: np.ndarray):
        """
        Backward propagation; gradient descent weight update.

        Parameters
        ----------
        x    : (batch_size, 28, 28)
        y    : (batch_size,)   integer labels
        pred : (batch_size, 10)  softmax output from forward()
        """
        batch_size = x.shape[0]

        # ── FC layer gradients ────────────────────────────────────────────────
        one_hot = np.zeros_like(pred)
        one_hot[np.arange(batch_size), y] = 1.0

        dz_fc  = (pred - one_hot) / batch_size              # (batch, 10)
        dw_fc  = self._flat.T @ dz_fc                        # (fc_input, 10)
        db_fc  = dz_fc.sum(axis=0)                           # (10,)
        d_flat = dz_fc @ self.w_fc.T                         # (batch, fc_input)

        # ── Un-flatten → back to conv map shape ───────────────────────────────
        d_conv_post = d_flat.reshape(batch_size,
                                     self.conv_out_h,
                                     self.conv_out_w)        # (batch, oH, oW)

        # ── Through ReLU ──────────────────────────────────────────────────────
        d_conv_pre = d_conv_post * relu_deriv(self._conv_pre)   # (batch, oH, oW)

        # ── Conv layer gradients ──────────────────────────────────────────────
        d_kernel, d_b_conv, _ = conv2d_backward(x, self.kernel, d_conv_pre)

        # ── Gradient descent updates ──────────────────────────────────────────
        self.w_fc   -= self.lr * dw_fc
        self.b_fc   -= self.lr * db_fc
        self.kernel -= self.lr * d_kernel
        self.b_conv -= self.lr * d_b_conv

    # -------------------------------------------------------------------- train
    def train(self, x: np.ndarray, y: np.ndarray) -> float:
        """
        One batch: forward → loss → backward.

        Returns
        -------
        loss : scalar float (mean cross-entropy for this batch)
        """
        pred = self.forward(x)
        loss = cross_entropy(pred, y)
        self.backward(x, y, pred)
        return loss


# ──────────────────────────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    # ── Hyperparameters ───────────────────────────────────────────────────────
    kernel_size    = 5          # student-defined; produces 24×24 feature maps
    learning_rate  = 0.05
    num_epochs     = 30

    conv_out = (28 - kernel_size + 1) ** 2
    print("=" * 55)
    print("  Task 2 – CNN MNIST Classifier (NumPy only)")
    print("=" * 55)
    print(f"  Architecture : Conv({kernel_size}×{kernel_size}, valid) + ReLU")
    print(f"                 → Flatten({conv_out}) → FC(10) + Softmax")
    print(f"  LR={learning_rate}  Epochs={num_epochs}  Batch=128")
    print("=" * 55)

    # ── Load data ─────────────────────────────────────────────────────────────
    train_loader, test_loader = load_data()

    # ── Build model ───────────────────────────────────────────────────────────
    model = CNN(kernel_size=kernel_size, lr=learning_rate)

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(num_epochs):
        total_loss    = 0.0
        correct_train = 0
        total_train   = 0

        for inputs, labels in train_loader:
            # inputs shape: (batch, 1, 28, 28) → squeeze channel dim
            x = inputs.squeeze(1).numpy()    # (batch, 28, 28)
            y = labels.numpy()

            loss = model.train(x, y)
            total_loss += loss

            preds = np.argmax(model.forward(x), axis=1)
            correct_train += np.sum(preds == y)
            total_train   += len(y)

        avg_loss  = total_loss / len(train_loader)
        train_acc = correct_train / total_train
        print(f"Epoch [{epoch+1:2d}/{num_epochs}]  "
              f"Loss: {avg_loss:.4f}  Train Acc: {train_acc*100:.2f}%")

    # ── Evaluation (unified evaluation code) ─────────────────────────────────
    correct_pred = 0
    total_pred   = 0

    for inputs, labels in test_loader:
        x    = inputs.squeeze(1).numpy()     # (batch, 28, 28)
        y    = labels.numpy()
        pred = model.forward(x)
        predicted_labels = np.argmax(pred, axis=1)
        correct_pred += np.sum(predicted_labels == y)
        total_pred   += len(labels)

    print("\n" + "=" * 55)
    print(f"  Test Accuracy: {correct_pred / total_pred * 100:.2f}%")
    print("=" * 55)


if __name__ == "__main__":
    main()
