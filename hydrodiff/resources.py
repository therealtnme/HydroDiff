"""Portable half-budget helpers for HydroDiff command-line workloads."""

from __future__ import annotations

import math
import os
import sys
import warnings
from dataclasses import dataclass


MAX_RESOURCE_FRACTION = 0.5


@dataclass(frozen=True)
class ResourceBudget:
    fraction: float
    cpu_threads: int
    accelerator: str | None


@dataclass(frozen=True)
class WorkerBudget:
    workers: int
    threads_per_worker: int
    fraction_per_worker: float


def select_device(torch, requested: str = "auto"):
    """Choose an explicitly requested backend or prefer CUDA, then MPS, then CPU."""
    choices = {"cpu": True}
    choices["cuda"] = bool(getattr(torch, "cuda", None) is not None and torch.cuda.is_available())
    choices["mps"] = bool(
        getattr(getattr(torch, "backends", None), "mps", None) is not None
        and torch.backends.mps.is_available()
    )
    choices["xpu"] = bool(getattr(torch, "xpu", None) is not None and torch.xpu.is_available())
    if requested == "auto":
        requested = next((name for name in ("cuda", "mps", "xpu", "cpu") if choices[name]), "cpu")
    if requested not in choices:
        raise ValueError("device must be auto, cpu, cuda, mps, or xpu")
    if not choices[requested]:
        raise RuntimeError(f"requested device {requested!r} is unavailable")
    return torch.device(requested)


def capture_rng_state(torch, device=None):
    """Save CPU plus selected-device global RNG state for exact same-backend training resume."""
    state = {"cpu": torch.get_rng_state()}
    if device is not None and getattr(device, "type", str(device).split(":", 1)[0]) != "cpu":
        device_type = device.type if hasattr(device, "type") else str(device).split(":", 1)[0]
        backend = getattr(torch, device_type, None)
        getter = getattr(backend, "get_rng_state", None)
        if getter is not None:
            try:
                state["device"] = getter(device)
            except TypeError:
                state["device"] = getter()
            state["device_type"] = device_type
    return state


def restore_rng_state(torch, state, device=None):
    """Restore new CPU/device states or legacy CPU-only tensor checkpoints."""
    if not isinstance(state, dict):  # checkpoints saved before accelerator RNG capture
        torch.set_rng_state(state)
        return
    torch.set_rng_state(state["cpu"])
    device_type = device.type if hasattr(device, "type") else str(device).split(":", 1)[0] if device else "cpu"
    if "device" in state and state.get("device_type") == device_type and device_type != "cpu":
        backend = getattr(torch, device_type, None)
        setter = getattr(backend, "set_rng_state", None)
        if setter is not None:
            try:
                setter(state["device"], device)
            except TypeError:
                setter(state["device"])


def resource_fraction(value: float | None = None) -> float:
    """Return the requested budget, never above the user's half-device cap."""
    if value is None:
        value = float(os.environ.get("HYDRODIFF_RESOURCE_FRACTION", MAX_RESOURCE_FRACTION))
    value = float(value)
    if not math.isfinite(value) or not 0 < value <= MAX_RESOURCE_FRACTION:
        raise ValueError(f"resource fraction must be in (0, {MAX_RESOURCE_FRACTION}]")
    return value


def available_cpu_count() -> int:
    """Respect process quotas/affinity where Python exposes them."""
    count = getattr(os, "process_cpu_count", lambda: None)()
    if not count and hasattr(os, "sched_getaffinity"):
        try:
            count = len(os.sched_getaffinity(0))
        except OSError:
            count = None
    return max(1, int(count or os.cpu_count() or 1))


def cpu_thread_budget(fraction: float | None = None, available: int | None = None) -> int:
    fraction = resource_fraction(fraction)
    count = available_cpu_count() if available is None else max(1, int(available))
    return max(1, math.floor(count * fraction))


def available_memory_bytes() -> int | None:
    """Best-effort available host RAM without a required monitoring dependency."""
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except ImportError:
        pass
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return int(pages * page_size)
    except (AttributeError, OSError, ValueError):
        return None


def memory_buffer_budget(fraction: float | None = None, available: int | None = None) -> int | None:
    """Bytes a data buffer may use from currently available host RAM."""
    fraction = resource_fraction(fraction)
    available = available_memory_bytes() if available is None else int(available)
    return None if available is None or available <= 0 else max(1, int(available * fraction))


def split_worker_budget(
    workers: int,
    requested_threads: int | None = None,
    fraction: float | None = None,
    available_cpus: int | None = None,
) -> WorkerBudget:
    """Divide one half-device budget across concurrent worker processes."""
    if workers < 1 or (requested_threads is not None and requested_threads < 1):
        raise ValueError("workers and requested_threads must be positive")
    fraction = resource_fraction(fraction)
    total_threads = cpu_thread_budget(fraction, available_cpus)
    worker_count = min(workers, total_threads)
    per_worker_threads = max(1, total_threads // worker_count)
    if requested_threads is not None:
        per_worker_threads = min(per_worker_threads, requested_threads)
    return WorkerBudget(
        workers=worker_count,
        threads_per_worker=per_worker_threads,
        fraction_per_worker=fraction / worker_count,
    )


def configure_torch_resources(torch, requested_threads: int | None = None) -> ResourceBudget:
    """Cap PyTorch CPU threads and the active accelerator allocator before model allocation."""
    fraction = resource_fraction()
    thread_cap = cpu_thread_budget(fraction)
    if requested_threads is not None and requested_threads < 1:
        raise ValueError("requested_threads must be positive")
    threads = min(thread_cap, requested_threads) if requested_threads else thread_cap
    torch.set_num_threads(threads)

    accelerator = None
    if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
        setter = getattr(torch.cuda, "set_per_process_memory_fraction", None)
        if setter is None:
            warnings.warn(
                "PyTorch cannot cap the CUDA allocator; CPU and host-buffer caps still apply", RuntimeWarning
            )
        else:
            setter(fraction)
            accelerator = "cuda"
    elif (
        getattr(getattr(torch, "backends", None), "mps", None) is not None
        and torch.backends.mps.is_available()
    ):
        setter = getattr(getattr(torch, "mps", None), "set_per_process_memory_fraction", None)
        if setter is None:
            warnings.warn(
                "PyTorch cannot cap the MPS allocator; CPU and host-buffer caps still apply", RuntimeWarning
            )
        else:
            setter(fraction)
            accelerator = "mps"
    elif getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
        setter = getattr(torch.xpu, "set_per_process_memory_fraction", None)
        if setter is None:
            warnings.warn(
                "PyTorch cannot cap the XPU allocator; CPU and host-buffer caps still apply", RuntimeWarning
            )
        else:
            setter(fraction)
            accelerator = "xpu"
    return ResourceBudget(fraction=fraction, cpu_threads=threads, accelerator=accelerator)
