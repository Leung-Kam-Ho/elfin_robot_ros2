from types import SimpleNamespace

import pytest

from elfin5_vla_bridge.web_test.vla_policy import resolve_policy_device


def fake_torch(*, cuda=False, mps=False):
    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda),
        backends=SimpleNamespace(
            mps=SimpleNamespace(is_available=lambda: mps),
        ),
    )


def test_auto_device_prefers_cuda_then_mps_then_cpu():
    assert resolve_policy_device("auto", fake_torch(cuda=True, mps=True)) == "cuda"
    assert resolve_policy_device("auto", fake_torch(mps=True)) == "mps"
    assert resolve_policy_device("auto", fake_torch()) == "cpu"


def test_explicit_mps_requires_available_backend():
    assert resolve_policy_device("mps", fake_torch(mps=True)) == "mps"
    with pytest.raises(RuntimeError, match="MPS.*unavailable"):
        resolve_policy_device("mps", fake_torch())


def test_device_names_are_validated():
    with pytest.raises(ValueError, match="cuda, mps, cpu, or auto"):
        resolve_policy_device("tpu", fake_torch())
