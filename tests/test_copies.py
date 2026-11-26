"""Arrays to the card, and numbers back from it (`ygo_training.copies`)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ygo_training import copies

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def batch() -> dict[str, np.ndarray]:
    generator = np.random.default_rng(3)
    cards = generator.integers(0, 1000, size=(5, 7, 3)).astype(np.int64)
    return {
        "card": cards,
        "mask": generator.random((5, 7)) > 0.5,
        "numeric": generator.random((5, 7, 4)).astype(np.float32),
        "single": np.array(3, dtype=np.int64),
        "none": np.zeros((5, 0, 2), dtype=np.float32),
        # Cut out of a wider array: laid out anew, as a copy of its own is.
        "cut": cards[:, :4, :2],
        # Transposed: a copy of its own keeps its strides.
        "turned": generator.random((6, 3)).astype(np.float32).T,
        "short": np.arange(5, dtype=np.int32),
        "bytes": np.arange(7, dtype=np.uint8),
    }


@pytest.mark.parametrize("device", DEVICES)
def test_a_batch_arrives_as_its_arrays_copied_one_by_one_would(device: str) -> None:
    arrays = batch()
    found = copies.sent(arrays, device)
    assert list(found) == list(arrays)
    for name, array in arrays.items():
        alone = torch.from_numpy(array).to(device)
        there = found[name]
        assert there.device.type == device, name
        assert (there.dtype, there.shape, there.stride()) == (
            alone.dtype,
            alone.shape,
            alone.stride(),
        ), name
        assert torch.equal(there.cpu(), alone.cpu()), name
        if device == "cuda" and there.numel():
            assert there.data_ptr() % copies.ALIGN == 0, name


@pytest.mark.parametrize("device", DEVICES)
def test_numbers_are_those_torch_tensor_makes(device: str) -> None:
    for data, dtype in (([1.5, 2.0, 1e-9], None), ([1, -2, 3], None), ([0.1, 7], torch.float32)):
        made = copies.tensor(data, device, dtype)
        alone = torch.tensor(data, dtype=dtype, device=device)
        assert made.device.type == device
        assert made.dtype == alone.dtype
        assert torch.equal(made, alone)
    moved = copies.moved(torch.arange(4), device)
    assert moved.device.type == device and torch.equal(moved.cpu(), torch.arange(4))


@pytest.mark.parametrize("device", DEVICES)
def test_numbers_read_back_at_once_are_those_read_one_by_one(device: str) -> None:
    values = [
        torch.tensor(0.1, device=device),
        2.5,
        torch.tensor(3, device=device),
        torch.tensor(1e-8, dtype=torch.float64, device=device),
        torch.tensor(-0.3, device=device),
        torch.tensor(True, device=device),
    ]
    expected = [float(value) if isinstance(value, torch.Tensor) else value for value in values]
    assert copies.floats(values) == expected
    assert copies.floats([]) == []
    first, second = copies.fetched(torch.arange(3, device=device), torch.ones(2, device=device))
    assert first.device.type == second.device.type == "cpu"
    assert first.tolist() == [0, 1, 2] and second.tolist() == [1.0, 1.0]
