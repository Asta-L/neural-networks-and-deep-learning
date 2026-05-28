"""Explained Network 2: cross-entropy, regularization, and tuning."""

from __future__ import annotations

import gzip
import json
import math
import pickle
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "mnist.pkl.gz"


def load_data(path: Path = DATA_PATH):
    with gzip.open(path, "rb") as f:
        unpickler = pickle._Unpickler(f)
        unpickler.encoding = "latin1"
        return unpickler.load()


def vectorized_result(digit: int) -> np.ndarray:
    e = np.zeros((10, 1))
    e[digit] = 1.0
    return e


def load_data_wrapper(path: Path = DATA_PATH):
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


class QuadraticCost:
    """Squared error cost: output delta includes sigmoid_prime(z)."""

    @staticmethod
    def fn(a: np.ndarray, y: np.ndarray) -> float:
        return 0.5 * np.linalg.norm(a - y) ** 2

    @staticmethod
    def delta(z: np.ndarray, a: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (a - y) * sigmoid_prime(z)


class CrossEntropyCost:
    """Cross-entropy cost: output delta simplifies to a-y."""

    @staticmethod
    def fn(a: np.ndarray, y: np.ndarray) -> float:
        return np.sum(np.nan_to_num(-y * np.log(a) - (1 - y) * np.log(1 - a)))

    @staticmethod
    def delta(z: np.ndarray, a: np.ndarray, y: np.ndarray) -> np.ndarray:
        return a - y


@dataclass(frozen=True)
class TrialResult:
    sizes: list[int]
    eta: float
    lmbda: float
    mini_batch_size: int
    epochs: int
    validation_accuracy: int
    validation_size: int
    cost_name: str

    @property
    def validation_percent(self) -> float:
        return 100.0 * self.validation_accuracy / self.validation_size


class Network:
    def __init__(self, sizes: list[int], cost=CrossEntropyCost):
        self.num_layers = len(sizes)
        self.sizes = sizes
        self.cost = cost
        self.default_weight_initializer()

    def default_weight_initializer(self):
        """Xavier-style idea: std is 1/sqrt(number of incoming weights)."""
        self.biases = [np.random.randn(y, 1) for y in self.sizes[1:]]
        self.weights = [np.random.randn(y, x) / np.sqrt(x) for x, y in zip(self.sizes[:-1], self.sizes[1:])]

    def large_weight_initializer(self):
        """Network 1 style initialization, kept for comparison."""
        self.biases = [np.random.randn(y, 1) for y in self.sizes[1:]]
        self.weights = [np.random.randn(y, x) for x, y in zip(self.sizes[:-1], self.sizes[1:])]

    def feedforward(self, a: np.ndarray) -> np.ndarray:
        for b, w in zip(self.biases, self.weights):
            a = sigmoid(np.dot(w, a) + b)
        return a

    def SGD(self, training_data, epochs: int, mini_batch_size: int, eta: float,
            lmbda: float = 0.0, evaluation_data=None,
            monitor_evaluation_cost: bool = False, monitor_evaluation_accuracy: bool = False,
            monitor_training_cost: bool = False, monitor_training_accuracy: bool = False):
        n = len(training_data)
        n_eval = len(evaluation_data) if evaluation_data else None
        evaluation_cost, evaluation_accuracy = [], []
        training_cost, training_accuracy = [], []
        for epoch in range(epochs):
            start = time.time()
            random.shuffle(training_data)
            mini_batches = [training_data[k:k + mini_batch_size] for k in range(0, n, mini_batch_size)]
            for mini_batch in mini_batches:
                self.update_mini_batch(mini_batch, eta, lmbda, n)
            print(f"Epoch {epoch} training complete in {time.time() - start:.2f} seconds")
            if monitor_training_cost:
                cost = self.total_cost(training_data, lmbda)
                training_cost.append(cost)
                print(f"Cost on training data: {cost}")
            if monitor_training_accuracy:
                accuracy = self.accuracy(training_data, convert=True)
                training_accuracy.append(accuracy)
                print(f"Accuracy on training data: {accuracy} / {n}")
            if monitor_evaluation_cost:
                cost = self.total_cost(evaluation_data, lmbda, convert=True)
                evaluation_cost.append(cost)
                print(f"Cost on evaluation data: {cost}")
            if monitor_evaluation_accuracy:
                accuracy = self.accuracy(evaluation_data)
                evaluation_accuracy.append(accuracy)
                print(f"Accuracy on evaluation data: {accuracy} / {n_eval}")
        return evaluation_cost, evaluation_accuracy, training_cost, training_accuracy

    def update_mini_batch(self, mini_batch, eta: float, lmbda: float, n: int):
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]
        for x, y in mini_batch:
            delta_nabla_b, delta_nabla_w = self.backprop(x, y)
            nabla_b = [nb + dnb for nb, dnb in zip(nabla_b, delta_nabla_b)]
            nabla_w = [nw + dnw for nw, dnw in zip(nabla_w, delta_nabla_w)]
        # L2 derivation: C = C0 + (lambda/(2n))*sum(w^2), so dC/dw adds (lambda/n)*w.
        # Thus w <- (1 - eta*lambda/n)*w - eta*average_gradient.
        self.weights = [(1 - eta * (lmbda / n)) * w - (eta / len(mini_batch)) * nw for w, nw in zip(self.weights, nabla_w)]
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
        delta = self.cost.delta(zs[-1], activations[-1], y)
        nabla_b[-1] = delta
        nabla_w[-1] = np.dot(delta, activations[-2].T)
        for layer in range(2, self.num_layers):
            z = zs[-layer]
            delta = np.dot(self.weights[-layer + 1].T, delta) * sigmoid_prime(z)
            nabla_b[-layer] = delta
            nabla_w[-layer] = np.dot(delta, activations[-layer - 1].T)
        return nabla_b, nabla_w

    def accuracy(self, data, convert: bool = False) -> int:
        if convert:
            results = [(np.argmax(self.feedforward(x)), np.argmax(y)) for x, y in data]
        else:
            results = [(np.argmax(self.feedforward(x)), y) for x, y in data]
        return sum(int(predicted == actual) for predicted, actual in results)

    def total_cost(self, data, lmbda: float, convert: bool = False) -> float:
        cost = 0.0
        for x, y in data:
            a = self.feedforward(x)
            if convert:
                y = vectorized_result(y)
            cost += self.cost.fn(a, y) / len(data)
        cost += 0.5 * (lmbda / len(data)) * sum(np.linalg.norm(w) ** 2 for w in self.weights)
        return cost

    def save(self, filename: str):
        data = {"sizes": self.sizes, "weights": [w.tolist() for w in self.weights], "biases": [b.tolist() for b in self.biases], "cost": self.cost.__name__}
        with open(filename, "w") as f:
            json.dump(data, f)


def load(filename: str) -> Network:
    with open(filename, "r") as f:
        data = json.load(f)
    cost = getattr(sys.modules[__name__], data["cost"])
    net = Network(data["sizes"], cost=cost)
    net.weights = [np.array(w) for w in data["weights"]]
    net.biases = [np.array(b) for b in data["biases"]]
    return net


def log_uniform(low: float, high: float) -> float:
    return math.exp(random.uniform(math.log(low), math.log(high)))


def sample_lambda() -> float:
    """Include no-regularization plus log-scale positive values."""
    if random.random() < 0.2:
        return 0.0
    return log_uniform(0.01, 10.0)


def random_search(training_data, validation_data, trials: int = 8, epochs: int = 5,
                  seed: int = 0, max_train_examples: Optional[int] = 10000,
                  cost=CrossEntropyCost) -> list[TrialResult]:
    """Tune hyperparameters with validation accuracy.

    Random search is a strong, easy-to-understand industry baseline. More
    advanced workflows may use Bayesian optimization, but this is transparent
    and works well for learning.
    """
    old_state = random.getstate()
    random.seed(seed)
    if max_train_examples is not None:
        training_data = training_data[:max_train_examples]
    results = []
    for _ in range(trials):
        hidden_size = random.choice([30, 50, 100])
        eta = log_uniform(0.05, 1.0)
        lmbda = sample_lambda()
        mini_batch_size = random.choice([10, 20, 50])
        sizes = [784, hidden_size, 10]
        net = Network(sizes, cost=cost)
        net.SGD(training_data, epochs, mini_batch_size, eta, lmbda=lmbda)
        results.append(TrialResult(sizes, eta, lmbda, mini_batch_size, epochs, net.accuracy(validation_data), len(validation_data), cost.__name__))
    random.setstate(old_state)
    return sorted(results, key=lambda r: r.validation_accuracy, reverse=True)


if __name__ == "__main__":
    training_data, validation_data, test_data = load_data_wrapper()
    net = Network([784, 30, 10], cost=CrossEntropyCost)
    net.SGD(training_data[:1000], epochs=3, mini_batch_size=10, eta=0.5, lmbda=5.0,
            evaluation_data=validation_data[:200], monitor_evaluation_accuracy=True)
