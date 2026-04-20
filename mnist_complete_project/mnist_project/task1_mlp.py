"""
Task 1 – Manual MLP for MNIST Classification
CSC4851/6851 Course Project

Architecture:
    Input (784)  →  FC Layer 1 (hidden_size) + Sigmoid  →  FC Layer 2 (10) + Softmax
"""

import numpy as np
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


# ──────────────────────────────────────────────────────────────────────────────
#  Activation & Loss helpers
# ──────────────────────────────────────────────────────────────────────────────

def sigmoid(x):
    """Numerically stable sigmoid: σ(x) = 1 / (1 + e^{-x})"""
    return np.where(x >= 0,
                    1.0 / (1.0 + np.exp(-x)),
                    np.exp(x) / (1.0 + np.exp(x)))


def sigmoid_deriv(sig_out):
    """Derivative of sigmoid given its output: σ'= σ(1-σ)"""
    return sig_out * (1.0 - sig_out)


def softmax(x):
    """Row-wise softmax with numerical stability (subtract row max)."""
    shifted = x - x.max(axis=1, keepdims=True)
    exp_x   = np.exp(shifted)
    return exp_x / exp_x.sum(axis=1, keepdims=True)


def cross_entropy(pred, y_true, n_classes=10):
    """
    Mean cross-entropy loss over a batch.
    pred   : (batch, 10)  softmax probabilities
    y_true : (batch,)     integer class labels
    """
    batch_size = len(y_true)
    # clip to avoid log(0)
    pred_clipped = np.clip(pred, 1e-12, 1.0)
    loss = -np.sum(np.log(pred_clipped[np.arange(batch_size), y_true])) / batch_size
    return loss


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
#  MLP class
# ──────────────────────────────────────────────────────────────────────────────

class MLP:
    """
    2-layer MLP implemented entirely with NumPy.

    Layer 1 : FC  (input_size → hidden_size) + Sigmoid
    Layer 2 : FC  (hidden_size → output_size=10) + Softmax
    """

    def __init__(self, input_size: int, hidden_size: int, output_size: int, lr: float):
        self.lr = lr

        # --- weight initialisation (Gaussian) ---
        scale1 = np.sqrt(2.0 / input_size)          # He-style for stability
        scale2 = np.sqrt(2.0 / hidden_size)

        self.w1 = np.random.randn(input_size,  hidden_size) * scale1
        self.b1 = np.zeros(hidden_size)

        self.w2 = np.random.randn(hidden_size, output_size) * scale2
        self.b2 = np.zeros(output_size)

        # cache filled during forward, used in backward
        self._a1 = None   # post-sigmoid hidden activations
        self._z1 = None   # pre-activation hidden values

    # ------------------------------------------------------------------ forward
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward propagation.

        Parameters
        ----------
        x : (batch_size, 784)  flattened, normalised pixel values

        Returns
        -------
        pred : (batch_size, 10)  class probabilities from softmax
        """
        z1 = x @ self.w1 + self.b1          # (batch, hidden)
        a1 = sigmoid(z1)                     # (batch, hidden)

        z2 = a1 @ self.w2 + self.b2          # (batch, 10)
        pred = softmax(z2)                   # (batch, 10)

        # cache for backward pass
        self._z1 = z1
        self._a1 = a1
        return pred

    # ----------------------------------------------------------------- backward
    def backward(self, x: np.ndarray, y: np.ndarray, pred: np.ndarray):
        """
        Backward propagation via chain rule; gradient descent weight update.

        Parameters
        ----------
        x    : (batch_size, 784)  input batch
        y    : (batch_size,)      integer labels
        pred : (batch_size, 10)   softmax output from forward()
        """
        batch_size = x.shape[0]

        # ── Layer 2 gradients ─────────────────────────────────────────────────
        # ∂L/∂z2 = (pred - one_hot(y)) / batch  (softmax + cross-entropy combo)
        one_hot = np.zeros_like(pred)
        one_hot[np.arange(batch_size), y] = 1.0

        dz2 = (pred - one_hot) / batch_size          # (batch, 10)
        dw2 = self._a1.T @ dz2                        # (hidden, 10)
        db2 = dz2.sum(axis=0)                         # (10,)

        # ── Layer 1 gradients ─────────────────────────────────────────────────
        # backprop through FC2, then through sigmoid
        da1 = dz2 @ self.w2.T                          # (batch, hidden)
        dz1 = da1 * sigmoid_deriv(self._a1)            # (batch, hidden)
        dw1 = x.T @ dz1                                # (784, hidden)
        db1 = dz1.sum(axis=0)                          # (hidden,)

        # ── Gradient descent update ───────────────────────────────────────────
        self.w2 -= self.lr * dw2
        self.b2 -= self.lr * db2
        self.w1 -= self.lr * dw1
        self.b1 -= self.lr * db1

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
    input_size  = 28 * 28   # 784 – flattened MNIST pixel
    hidden_size = 256        # first FC layer width (student-defined)
    output_size = 10         # one neuron per digit class
    learning_rate = 0.1
    num_epochs  = 30         # max allowed by spec

    print("=" * 55)
    print("  Task 1 – MLP MNIST Classifier (NumPy only)")
    print("=" * 55)
    print(f"  Architecture : {input_size} → {hidden_size} (Sigmoid) → {output_size} (Softmax)")
    print(f"  LR={learning_rate}  Epochs={num_epochs}  Batch=128")
    print("=" * 55)

    # ── Load data ─────────────────────────────────────────────────────────────
    train_loader, test_loader = load_data()

    # ── Build model ───────────────────────────────────────────────────────────
    model = MLP(input_size, hidden_size, output_size, lr=learning_rate)

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(num_epochs):
        total_loss   = 0.0
        correct_train = 0
        total_train   = 0

        for inputs, labels in train_loader:
            x = inputs.view(-1, input_size).numpy()   # flatten to (batch, 784)
            y = labels.numpy()

            loss = model.train(x, y)
            total_loss += loss

            # training accuracy (optional logging)
            preds = np.argmax(model.forward(x), axis=1)
            correct_train += np.sum(preds == y)
            total_train   += len(y)

        avg_loss    = total_loss / len(train_loader)
        train_acc   = correct_train / total_train
        print(f"Epoch [{epoch+1:2d}/{num_epochs}]  "
              f"Loss: {avg_loss:.4f}  Train Acc: {train_acc*100:.2f}%")

    # ── Evaluation (unified evaluation code) ─────────────────────────────────
    correct_pred = 0
    total_pred   = 0

    for inputs, labels in test_loader:
        x    = inputs.view(-1, input_size).numpy()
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
