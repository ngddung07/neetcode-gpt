import numpy as np
from numpy.typing import NDArray
from typing import Tuple


class TrainingLoop:
    def train(self, X: NDArray[np.float64], y: NDArray[np.float64], epochs: int, lr: float) -> Tuple[NDArray[np.float64], float]:
        # X: (n_samples, n_features)
        # y: (n_samples,) targets
        # epochs: number of training iterations
        # lr: learning rate
        #
        # Model: y_hat = X @ w + b
        # Loss: MSE = (1/n) * sum((y_hat - y)^2)
        
        # return (np.round(w, 5), round(b, 5))
        n_samples, n_features = X.shape[0], X.shape[1]
        # Initialize w = zeros, b = 0
        w = np.zeros(n_features)
        b = 0.0
        for epoch in range(epochs):
            y_hat = X @ w + b
            dL_dw = 2 / n_samples * X.T @ (y_hat - y)
            dL_db = 2 / n_samples * np.sum(y_hat - y)
            w -= lr * dL_dw
            b -= lr * dL_db
        return (np.round(w, 5), np.round(b, 5))
