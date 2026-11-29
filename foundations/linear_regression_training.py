import numpy as np
from numpy.typing import NDArray


class Solution:
    def get_derivative(self, model_prediction: NDArray[np.float64], ground_truth: NDArray[np.float64], N: int, X: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.squeeze(2 * (model_prediction - ground_truth) @ X / N) 

    def get_model_prediction(self, X: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.squeeze(weights @ X.T)

    learning_rate = 0.01

    def train_model(
        self,
        X: NDArray[np.float64],
        Y: NDArray[np.float64],
        num_iterations: int,
        initial_weights: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        # For each iteration:
        #   1. Compute predictions with get_model_prediction(X, weights)
        #   2. For each weight index j, compute gradient with get_derivative()
        #   3. Update: weights[j] -= learning_rate * gradient
        # Return np.round(final_weights, 5)
        pass
        weights = initial_weights
        N = len(X)
        for i in range(num_iterations):
            model_prediction = self.get_model_prediction(X, weights)
            gradient = self.get_derivative(model_prediction, Y, N, X)
            weights -= self.learning_rate * gradient
        return np.round(weights, 5)
