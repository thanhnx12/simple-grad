import random
from dataclasses import dataclass

import numpy as np

from simplegrad.module import Linear
from simplegrad.ops import relu, sigmoid
from simplegrad.optim import SGD
from simplegrad.tensor import Tensor


def make_classification_dataset(n_per_class: int = 64, seed: int = 0):
    """Generate a linearly separable 2D dataset for binary classification."""
    rng = np.random.default_rng(seed)
    class0 = rng.normal(loc=(-1.0, -1.0), scale=0.3, size=(n_per_class, 2))
    class1 = rng.normal(loc=(1.0, 1.0), scale=0.3, size=(n_per_class, 2))
    features = np.vstack([class0, class1]).astype(np.float32)
    labels = np.concatenate(
        [np.zeros(n_per_class, dtype=np.float32), np.ones(n_per_class, dtype=np.float32)]
    )
    dataset = list(zip(features, labels))
    random.Random(seed).shuffle(dataset)
    return dataset


def mse_loss(pred: Tensor, target: Tensor) -> Tensor:
    """Mean-squared error for single-sample predictions."""
    diff = pred + Tensor(-target.data)
    return diff * diff


class TwoLayerNet:
    input_dim: int
    hidden_dim: int
    output_dim: int = 1

    def __init__(self, input_dim, hidden_dim):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.linear1 = Linear(self.input_dim, self.hidden_dim)
        self.linear2 = Linear(self.hidden_dim, self.output_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = self.linear1(x)
        x = relu(x)
        x = self.linear2(x)
        return sigmoid(x)

    def parameters(self):
        return self.linear1.parameters() + self.linear2.parameters()


def tensor_from_array(array) -> Tensor:
    return Tensor(np.array(array, dtype=np.float32).reshape(1, -1))


def tensor_from_label(label: float) -> Tensor:
    return Tensor(np.array([[label]], dtype=np.float32))


def evaluate_accuracy(model: TwoLayerNet, dataset) -> float:
    correct = 0
    for features, label in dataset:
        logits = model.forward(tensor_from_array(features))
        prediction = float(logits.data.squeeze() > 0.5)
        correct += prediction == float(label)
    return correct / len(dataset)


def average_loss(model: TwoLayerNet, dataset) -> float:
    total = 0.0
    for features, label in dataset:
        preds = model.forward(tensor_from_array(features))
        target = tensor_from_label(label)
        total += float(mse_loss(preds, target).data.squeeze())
    return total / len(dataset)


def main():
    random.seed(0)
    np.random.seed(0)
    dataset = make_classification_dataset()

    model = TwoLayerNet(input_dim=2, hidden_dim=16)
    optimizer = SGD(model.parameters(), lr=0.5)

    baseline_loss = average_loss(model, dataset)
    baseline_accuracy = evaluate_accuracy(model, dataset)

    # Demonstrate single-step loss reduction.
    first_features, first_label = dataset[0]
    first_x = tensor_from_array(first_features)
    first_y = tensor_from_label(first_label)
    initial_loss_tensor = mse_loss(model.forward(first_x), first_y)
    initial_loss = float(initial_loss_tensor.data.squeeze())

    optimizer.zero_grad()
    initial_loss_tensor.backward()
    optimizer.step()
    optimizer.zero_grad()

    updated_loss = float(mse_loss(model.forward(first_x), first_y).data.squeeze())
    print(f"Loss after first update: {initial_loss:.6f} -> {updated_loss:.6f}")

    # Continue training to show convergence.
    epochs = 50
    history = []
    for epoch in range(epochs):
        random.shuffle(dataset)
        total_loss = 0.0
        for features, label in dataset:
            x_tensor = tensor_from_array(features)
            y_tensor = tensor_from_label(label)

            preds = model.forward(x_tensor)
            loss = mse_loss(preds, y_tensor)
            total_loss += float(loss.data.squeeze())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        avg_loss = total_loss / len(dataset)
        history.append(avg_loss)
        if (epoch + 1) % 10 == 0:
            accuracy = evaluate_accuracy(model, dataset)
            print(f"Epoch {epoch + 1:02d} - loss: {avg_loss:.6f}, accuracy: {accuracy:.3f}")

    final_accuracy = evaluate_accuracy(model, dataset)
    final_loss = history[-1]
    print(f"Average loss: {baseline_loss:.6f} -> {final_loss:.6f}")
    print(f"Accuracy: {baseline_accuracy:.3f} -> {final_accuracy:.3f}")


if __name__ == "__main__":
    main()
