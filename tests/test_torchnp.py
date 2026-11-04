"""torch <-> numpy without torch's own bridge, and the CPU fallback for vocal separation. Both exist because of a broken environment (torch 2.1 built for numpy 1.x with numpy 2.4 installed,
and a torch build that predates the RTX 5090): the tests force those failures so they hold on a healthy machine too."""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import numpy as np
import pytest
torch = pytest.importorskip("torch")
from orchestrator import listener as L, torchnp


@pytest.fixture
def no_bridge(monkeypatch):
    """torch's numpy bridge as it is on the broken machine: both directions raise."""
    def boom(*a, **k):
        raise RuntimeError("Numpy is not available")
    monkeypatch.setattr(torch, "from_numpy", boom)
    real_numpy = torch.Tensor.numpy
    monkeypatch.setattr(torch.Tensor, "numpy", boom)
    return real_numpy


@pytest.mark.parametrize("dtype", ["float32", "float64", "int64", "int32", "int16", "uint8"])
def test_round_trip_is_exact_with_the_bridge_broken(no_bridge, dtype):
    a = (np.random.rand(3, 7) * 100).astype(dtype)
    t = torchnp.to_tensor(a)
    assert str(t.dtype) == f"torch.{dtype}" and tuple(t.shape) == (3, 7)
    b = torchnp.to_numpy(t)
    assert b.dtype == a.dtype and np.array_equal(a, b)


def test_results_are_copies_not_views_of_the_source(no_bridge):
    a = np.arange(6, dtype=np.float32)
    t = torchnp.to_tensor(a)
    a[0] = 99
    assert t[0].item() == 0.0
    b = torchnp.to_numpy(t)
    t[1] = 42
    assert b[1] == 1.0


def test_non_contiguous_empty_and_cuda_free_inputs(no_bridge):
    t = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()                 # a transposed view
    assert np.array_equal(torchnp.to_numpy(t), np.arange(12, dtype=np.float32).reshape(3, 4).T)
    assert torchnp.to_numpy(torch.zeros(0)).shape == (0,)
    assert torchnp.to_tensor(np.zeros((0, 2), np.float32)).shape == (0, 2)
    with pytest.raises(RuntimeError):                                          # a dtype the fallback does not know is still an error, not silent garbage
        torchnp.to_numpy(torch.zeros(2, dtype=torch.bool))


def test_the_normal_path_is_used_when_torch_numpy_works():
    a = np.random.rand(4, 3).astype(np.float32)
    assert np.array_equal(torchnp.to_numpy(torchnp.to_tensor(a)), a)


def test_separation_falls_back_to_the_cpu_when_the_gpu_cannot_run_kernels(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    real_zeros = torch.zeros
    def zeros(*a, **k):
        if k.get("device") == "cuda":
            raise RuntimeError("CUDA error: no kernel image is available for execution on the device")
        return real_zeros(*a, **k)
    monkeypatch.setattr(torch, "zeros", zeros)
    assert L.separation_device() == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert L.separation_device() == "cpu"
