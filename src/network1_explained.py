"""Explained Network 1: MNIST feedforward neural network from scratch.

This file is a study-friendly rewrite of the first fully connected MNIST
network. It keeps the implementation small and explicit, and adds a simple
validation-based hyperparameter search.
"""

from __future__ import annotations

import gzip
import math
import pickle
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "mnist.pkl.gz"


def load_data(path: Path = DATA_PATH):
    """Load raw MNIST arrays from the Python 2-era pickle file."""
    with gzip.open(path, "rb") as f:
        unpickler = pickle._Unpickler(f)
        unpickler.encoding = "latin1"
        return unpickler.load()


def vectorized_result(digit: int) -> np.ndarray:
    """Turn digit 5 into a 10D one-hot column vector."""
    e = np.zeros((10, 1))
    e[digit] = 1.0
    return e


def load_data_wrapper(path: Path = DATA_PATH):
    """Return MNIST in the shapes used by the network."""
    tr_d, va_d, te_d = load_data(path)
    training_inputs = [np.reshape(x, (784, 1)) for x in tr_d[0]]
    training_results = [vectorized_result(y) for y in tr_d[1]]
    training_data = list(zip(training_inputs, training_results))
    validation_inputs = [np.reshape(x, (784, 1)) for x in va_d[0]]
    validation_data = list(zip(validation_inputs, va_d[1]))
    test_inputs = [np.reshape(x, (784, 1)) for x in te_d[0]]
    test_data = list(zip(test_inputs, te_d[1]))
    return training_data, validation_data, test_data


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_prime(z: np.ndarray) -> np.ndarray:
    return sigmoid(z) * (1 - sigmoid(z))


@dataclass(frozen=True)
class TrialResult:
    sizes: list[int]
    eta: float
    mini_batch_size: int
    epochs: int
    validation_accuracy: int
    validation_size: int

    @property
    def validation_percent(self) -> float:
        return 100.0 * self.validation_accuracy / self.validation_size


class Network:
    """A small fully connected neural network trained with mini-batch SGD."""

    def __init__(self, sizes: list[int]):
        self.num_layers = len(sizes)
        self.sizes = sizes
        self.biases = [np.random.randn(y, 1) for y in sizes[1:]]
        self.weights = [np.random.randn(y, x) for x, y in zip(sizes[:-1], sizes[1:])]

    def feedforward(self, a: np.ndarray) -> np.ndarray:
        for b, w in zip(self.biases, self.weights):
            a = sigmoid(np.dot(w, a) + b)
        return a

    def SGD(self, training_data, epochs: int, mini_batch_size: int, eta: float, test_data=None):
        """Train the network with mini-batch SGD."""
        n = len(training_data)
        n_test = len(test_data) if test_data else None
        for epoch in range(epochs):
            start = time.time()
            random.shuffle(training_data)
            mini_batches = [training_data[k:k + mini_batch_size] for k in range(0, n, mini_batch_size)]
            for mini_batch in mini_batches:
                self.update_mini_batch(mini_batch, eta)
            elapsed = time.time() - start
            if test_data:
                print(f"Epoch {epoch}: {self.evaluate(test_data)} / {n_test}, took {elapsed:.2f} seconds")
            else:
                print(f"Epoch {epoch} complete in {elapsed:.2f} seconds")

    def update_mini_batch(self, mini_batch, eta: float):
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]
        for x, y in mini_batch:
            delta_nabla_b, delta_nabla_w = self.backprop(x, y)
            nabla_b = [nb + dnb for nb, dnb in zip(nabla_b, delta_nabla_b)]
            nabla_w = [nw + dnw for nw, dnw in zip(nabla_w, delta_nabla_w)]
        # The gradients are summed over the mini-batch, so divide by batch size.
        self.weights = [w - (eta / len(mini_batch)) * nw for w, nw in zip(self.weights, nabla_w)]
        self.biases = [b - (eta / len(mini_batch)) * nb for b, nb in zip(self.biases, nabla_b)]

    def backprop(self, x: np.ndarray, y: np.ndarray):
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]
        activation = x
        activations = [x]
        zs = []
        for b, w in zip(self.biases, self.weights):
            z = np.dot(w, activation) + b
            zs.append(z)
            activation = sigmoid(z)
            activations.append(activation)
        delta = self.cost_derivative(activations[-1], y) * sigmoid_prime(zs[-1])
        nabla_b[-1] = delta
        nabla_w[-1] = np.dot(delta, activations[-2].T)
        for layer in range(2, self.num_layers):
            z = zs[-layer]
            delta = np.dot(self.weights[-layer + 1].T, delta) * sigmoid_prime(z)
            nabla_b[-layer] = delta
            nabla_w[-layer] = np.dot(delta, activations[-layer - 1].T)
        return nabla_b, nabla_w

    def evaluate(self, test_data) -> int:
        results = [(np.argmax(self.feedforward(x)), y) for x, y in test_data]
        return sum(int(predicted == actual) for predicted, actual in results)

    @staticmethod
    def cost_derivative(output_activations: np.ndarray, y: np.ndarray) -> np.ndarray:
        return output_activations - y


def log_uniform(low: float, high: float) -> float:
    """Sample on log scale, useful for learning rates."""
    return math.exp(random.uniform(math.log(low), math.log(high)))


def random_search(training_data, validation_data, trials: int = 8, epochs: int = 5,
                  seed: int = 0, max_train_examples: Optional[int] = 10000) -> list[TrialResult]:
    """Tune simple hyperparameters using validation accuracy.

    Random search is an easy industry-standard baseline. It is less biased than
    hand-picking one grid, and learning rate is sampled on a log scale because
    useful values often differ multiplicatively.
    """
    old_state = random.getstate()
    random.seed(seed)
    if max_train_examples is not None:
        training_data = training_data[:max_train_examples]
    results = []
    for _ in range(trials):
        hidden_size = random.choice([30, 50, 100])
        eta = log_uniform(0.5, 5.0)
        mini_batch_size = random.choice([10, 20, 50])
        sizes = [784, hidden_size, 10]
        net = Network(sizes)
        net.SGD(training_data, epochs, mini_batch_size, eta)
        results.append(TrialResult(sizes, eta, mini_batch_size, epochs, net.evaluate(validation_data), len(validation_data)))
    random.setstate(old_state)
    return sorted(results, key=lambda r: r.validation_accuracy, reverse=True)


if __name__ == "__main__":
    training_data, validation_data, test_data = load_data_wrapper()
    net = Network([784, 30, 10])
    net.SGD(training_data[:1000], epochs=3, mini_batch_size=10, eta=3.0, test_data=test_data[:200])
