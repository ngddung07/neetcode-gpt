import numpy as np
from typing import Tuple, List


class BatchNormalization:
    def batch_norm(self, x: List[List[float]], gamma: List[float], beta: List[float],
                   running_mean: List[float], running_var: List[float],
                   momentum: float, eps: float, training: bool) -> Tuple[List[List[float]], List[float], List[float]]:
        # During training: normalize using batch statistics, then update running stats
        # During inference: normalize using running stats (no batch stats needed)
        # Apply affine transform: y = gamma * x_hat + beta
        # Return (y, running_mean, running_var), all rounded to 4 decimals as lists
        x = np.array(x).T
        if training:
            y = []
            batch_mean = []
            batch_var = []
            for index, batch in enumerate(x):
                mean, var = batch.mean(), batch.var()
                batch_mean.append(mean)
                batch_var.append(var)
                batch_hat = (batch - mean)/np.sqrt(var + eps)
                y.append(np.round(gamma[index] * batch_hat + beta[index], 4))
            running_mean = [np.round((1 - momentum) * a + momentum * b, 4) for a, b in zip(running_mean, batch_mean)]
            running_var = [np.round((1 - momentum) * a + momentum * b, 4) for a, b in zip(running_var, batch_var)]
            return (np.array(y).T.tolist(), running_mean, running_var)
        else:
            y = []
            for index, batch in enumerate(x):
                batch_hat = (batch - running_mean[index])/np.sqrt(running_var[index] + eps)
                y.append(np.round(gamma[index] * batch_hat + beta[index], 4))
            return (np.array(y).T.tolist(), running_mean, running_var)
