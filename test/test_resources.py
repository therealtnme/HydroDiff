from types import SimpleNamespace

import pytest

from hydrodiff.resources import (
    capture_rng_state,
    configure_torch_resources,
    cpu_thread_budget,
    memory_buffer_budget,
    restore_rng_state,
    select_device,
    split_worker_budget,
)


def test_cpu_threads_are_capped_at_half(monkeypatch):
    import hydrodiff.resources as resources

    monkeypatch.setattr(resources, "available_cpu_count", lambda: 10)
    calls = []
    torch = SimpleNamespace(set_num_threads=calls.append)
    budget = configure_torch_resources(torch, requested_threads=9)
    assert calls == [5]
    assert budget.cpu_threads == 5
    assert budget.fraction == 0.5


def test_accelerator_allocator_is_capped(monkeypatch):
    import hydrodiff.resources as resources

    monkeypatch.setattr(resources, "available_cpu_count", lambda: 4)
    limits = []
    cuda = SimpleNamespace(is_available=lambda: True, set_per_process_memory_fraction=limits.append)
    torch = SimpleNamespace(set_num_threads=lambda _: None, cuda=cuda)
    budget = configure_torch_resources(torch)
    assert limits == [0.5]
    assert budget.accelerator == "cuda"


def test_old_accelerator_api_keeps_cpu_budget_and_warns(monkeypatch):
    import hydrodiff.resources as resources

    monkeypatch.setattr(resources, "available_cpu_count", lambda: 2)
    mps = SimpleNamespace(is_available=lambda: True)
    torch = SimpleNamespace(
        set_num_threads=lambda _: None,
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=mps),
        mps=SimpleNamespace(),
    )
    with pytest.warns(RuntimeWarning, match="cannot cap the MPS allocator"):
        budget = configure_torch_resources(torch)
    assert budget.cpu_threads == 1
    assert budget.accelerator is None


def test_memory_buffer_uses_half_available_ram():
    assert memory_buffer_budget(available=10_000) == 5_000
    assert memory_buffer_budget(available=0) is None


def test_concurrent_workers_share_cpu_and_accelerator_budgets():
    budget = split_worker_budget(workers=8, fraction=0.5, available_cpus=8)
    assert budget.workers == 4
    assert budget.threads_per_worker == 1
    assert budget.fraction_per_worker == 0.125


def test_minimum_cpu_and_fraction_validation():
    assert cpu_thread_budget(available=1) == 1
    with pytest.raises(ValueError, match="resource fraction"):
        cpu_thread_budget(fraction=0.75, available=8)


def test_device_selection_prefers_accelerator_and_rejects_unavailable():
    torch = SimpleNamespace(
        device=lambda name: name,
        cuda=SimpleNamespace(is_available=lambda: False),
        xpu=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
    )
    assert select_device(torch) == "mps"
    assert select_device(torch, "cpu") == "cpu"
    with pytest.raises(RuntimeError, match="unavailable"):
        select_device(torch, "cuda")


def test_rng_checkpoint_round_trips_cpu_and_legacy_state():
    import torch

    torch.manual_seed(21)
    state = capture_rng_state(torch, torch.device("cpu"))
    expected = torch.rand(5)
    restore_rng_state(torch, state, torch.device("cpu"))
    assert torch.equal(torch.rand(5), expected)
    restore_rng_state(torch, state["cpu"], torch.device("cpu"))
    assert torch.equal(torch.rand(5), expected)


def test_rng_checkpoint_round_trips_selected_accelerator_api(monkeypatch):
    import torch

    device_state = torch.tensor([3], dtype=torch.uint8)
    calls = []
    backend = SimpleNamespace(
        get_rng_state=lambda device: device_state,
        set_rng_state=lambda state, device: calls.append((state, device)),
    )
    monkeypatch.setattr(torch, "mps", backend, raising=False)
    device = torch.device("mps")
    state = capture_rng_state(torch, device)
    assert state["device_type"] == "mps" and torch.equal(state["device"], device_state)
    restore_rng_state(torch, state, device)
    assert len(calls) == 1 and calls[0][1] == device and torch.equal(calls[0][0], device_state)


def test_epoch_batches_cover_each_example_once_and_resume():
    import torch
    from train import take_epoch_batch

    generator = torch.Generator().manual_seed(17)
    order = None
    offset = 0
    got = []
    while True:
        batch, order, offset = take_epoch_batch(7, 3, generator, order, offset)
        got.extend(batch.tolist())
        if offset == 7:
            break
    assert len(got) == 7 and sorted(got) == list(range(7))

    gen_a = torch.Generator().manual_seed(23)
    _, order_a, offset_a = take_epoch_batch(9, 4, gen_a)
    expected, _, _ = take_epoch_batch(9, 4, gen_a, order_a, offset_a)
    gen_b = torch.Generator().manual_seed(23)
    _, order_b, offset_b = take_epoch_batch(9, 4, gen_b)
    resumed, _, _ = take_epoch_batch(9, 4, gen_b, order_b, offset_b)
    assert torch.equal(expected, resumed)
