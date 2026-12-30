import numpy as np
from typing import List


class MultiLayerBackprop:
    def forward_and_backward(self,
                              x: List[float],
                              W1: List[List[float]], b1: List[float],
                              W2: List[List[float]], b2: List[float],
                              y_true: List[float]) -> dict:
        # Architecture: x -> Linear(W1, b1) -> ReLU -> Linear(W2, b2) -> predictions
        # Loss: MSE = mean((predictions - y_true)^2)
        #
        # Return dict with keys:
        #   'loss':  float (MSE loss, rounded to 4 decimals)
        #   'dW1':   2D list (gradient w.r.t. W1, rounded to 4 decimals)
        #   'db1':   1D list (gradient w.r.t. b1, rounded to 4 decimals)
        #   'dW2':   2D list (gradient w.r.t. W2, rounded to 4 decimals)
        #   'db2':   1D list (gradient w.r.t. b2, rounded to 4 decimals)
        pass
        # convert to Numpy array
        x = np.array(x)
        W1 = np.array(W1)
        b1 = np.array(b1)
        W2 = np.array(W2)
        b2 = np.array(b2)
        y_true = np.array(y_true)

        # Linear function calculation
        def Linear(x, w, b):
            return x @ w.T + b

        # ReLU function calculation
        def ReLU(x):
            return np.where(x >= 0, x, 0)

        # MSE loss calculation
        def MSE(y_pred, y_true):
            return np.mean((y_pred - y_true) ** 2)
        # derivative of MSE w.r.t y_pred
        def MSEdev(y_pred, y_true):
            return 2 / len(y_true) * (y_pred - y_true)

        # Layer 1 calculation
        x1 = Linear(x, W1, b1)
        # Layer 2 calculation
        x2 = ReLU(x1)
        # Layer 3 calculation
        pred = Linear(x2, W2, b2)
        # Loss calculation
        loss = MSE(pred, y_true)
        # Backtrack from loss to layer 3
        dL_dpred = MSEdev(pred, y_true)
        # Product rule for derivative
        dL_dW2 = np.outer(dL_dpred, x2)
        dL_db2 = dL_dpred
        dL_dx2 = dL_dpred @ W2
        # Backtrack from loss to layer 1
        dL_dx1 = dL_dx2 * np.where(x2 > 0, 1, 0)
        dL_dW1 = np.outer(dL_dx1, x)
        dL_db1 = dL_dx1

        return {
            'loss': round(float(loss), 4),
            'dW1': np.round(dL_dW1, 4).tolist(),
            'db1': np.round(dL_db1, 4).tolist(),
            'dW2': np.round(dL_dW2, 4).tolist(),
            'db2': np.round(dL_db2, 4).tolist()
        }