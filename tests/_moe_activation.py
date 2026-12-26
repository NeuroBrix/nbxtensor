"""The gate activations of a fused mixture-of-experts layer, in fp64, once for every test that sums such a layer."""
import math

import numpy as np


def act64(g, activation="silu"):
    if activation == "silu":
        return g / (1.0 + np.exp(-g))
    if activation == "gelu":
        return 0.5 * g * (1.0 + np.vectorize(math.erf)(g / math.sqrt(2.0)))
    if activation == "gelu_tanh":
        return 0.5 * g * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (g + 0.044715 * (g ** 3))))
    raise ValueError(activation)
