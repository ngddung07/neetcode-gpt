import numpy as np
from typing import List


class RMSNormalization:
    def rms_norm(self, x: List[float], gamma: List[float], eps: float) -> List[float]:
        # Implement RMS Normalization (similar to LayerNorm but without mean centering or beta)
        x = np.array(x)
        RMS = np.sqrt(np.mean(x * x) + eps)
        # Normalize x, then scale by gamma
        x_norm = x / RMS
        output = np.array(gamma) * x_norm
        # Return result rounded to 4 decimal places as a list
        return np.round(output, 4).tolist()
