"""Matrix conversions for comparing the batch backends."""

import numpy as np
from scipy.sparse import csr_matrix

from moli.types import TORCH_AVAILABLE

BACKENDS = ["float64", "float32", "csr"]
if TORCH_AVAILABLE:
    import torch

    BACKENDS.append("cpu")
    if torch.cuda.is_available():
        BACKENDS.append("cuda")


def as_backend(data, backend):
    if backend == "csr":
        return csr_matrix(data) if data.ndim == 2 else data
    if backend in ("cpu", "cuda"):
        return torch.tensor(data, device=backend, dtype=torch.float32)
    return data.astype(backend)


def as_numpy(data):
    if isinstance(data, csr_matrix):
        return data.toarray()
    if isinstance(data, np.ndarray):
        return data
    return data.detach().cpu().numpy()
