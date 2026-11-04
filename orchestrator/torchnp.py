"""torch <-> numpy that keeps working when torch's own numpy bridge does not.

torch 2.1 was built against numpy 1.x. With numpy 2 installed (it was, on 2026-10-16, by a pip upgrade of the shared Python), `torch.from_numpy(a)` and `tensor.numpy()` raise
"RuntimeError: Numpy is not available", which broke the vocal separation behind song transcription. These two functions try the normal call first and, only when it fails, copy through
plain memory (the buffer protocol one way, a ctypes view of the tensor's memory the other), so nothing here depends on how torch and numpy were built."""
from __future__ import annotations

import ctypes

import numpy as np

_CT = {"float32": ctypes.c_float, "float64": ctypes.c_double, "int32": ctypes.c_int32, "int64": ctypes.c_int64, "int16": ctypes.c_int16, "uint8": ctypes.c_uint8}


def to_tensor(arr: np.ndarray):
    """A torch tensor with the same shape, dtype and values as `arr` (a copy)."""
    import torch
    arr = np.ascontiguousarray(arr)
    try:
        return torch.from_numpy(arr).clone()
    except RuntimeError:                                  # "Numpy is not available"
        dt = getattr(torch, str(arr.dtype))
        if arr.size == 0:                                 # torch.frombuffer refuses an empty buffer
            return torch.zeros(arr.shape, dtype=dt)
        return torch.frombuffer(bytearray(arr.tobytes()), dtype=dt).reshape(arr.shape).clone()


def to_numpy(t) -> np.ndarray:
    """A numpy array with the same shape, dtype and values as the tensor `t` (a copy; moved to the CPU first)."""
    t = t.detach().cpu().contiguous()
    try:
        return t.numpy().copy()
    except RuntimeError:                                  # "Numpy is not available"
        name = str(t.dtype).replace("torch.", "")
        ct = _CT.get(name)
        if ct is None:
            raise
        n = t.numel()
        flat = np.ctypeslib.as_array((ct * n).from_address(t.data_ptr())) if n else np.zeros(0, dtype=name)
        return flat.reshape(tuple(t.shape)).copy()
