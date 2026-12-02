import numpy as np
from numpy.typing import NDArray


class Solution:
    def get_positional_encoding(self, seq_len: int, d_model: int) -> NDArray[np.float64]:
        # PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
        # PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
        #
        # Hint: Use np.arange() to create position and dimension index vectors,
        # then compute all values at once with broadcasting (no loops needed).
        # Assign sine to even columns (PE[:, 0::2]) and cosine to odd columns (PE[:, 1::2]).
        # Round to 5 decimal places.
        PE = np.array([np.array([(1e-4) ** ((i - 1) / d_model) for i in range(d_model)]) * pos for pos in range(seq_len)])
        PE[:, 0::2] = np.round(np.sin(PE[:, 0::2] * (1e-4) ** (1/d_model)), 5)
        PE[:, 1::2] = np.round(np.cos(PE[:, 1::2]), 5)
        return PE
