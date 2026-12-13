"""Objective evaluation helpers shared by the GMM experiments."""

import sys

import numpy as np

from flow_schedule.objectives import bound, euler, leading, lip


def _marginal_draws(model, generator, sample_count):
    eta = generator.standard_normal((sample_count, 2))
    component = np.where(generator.random(sample_count) < model.p, 1.0, -1.0)
    return eta, component


def _finite(value):
    return float(value) if np.isfinite(value) else None


def _endpoint_error(result, reference):
    error = result.endpoint - reference
    with np.errstate(over="ignore", invalid="ignore"):
        squared_error = np.sum(error**2, axis=-1)
    failed = result.nonfinite | ~np.isfinite(squared_error)
    return error, squared_error, failed


def _evaluate(method, model, schedule, z, reference, marginal, n_steps, numerics, *, fine=False):
    """Return the fit objective and work recorded by the underlying evaluator."""
    if method == "LIP":
        nodes = numerics["lip_refined_nodes" if fine else "lip_nodes"]
        return lip(model, schedule, *marginal, nodes=nodes).value, 0, nodes
    if method == "BOUND":
        steps = numerics["bound_refined_steps" if fine else "bound_steps"]
        value = bound(model, schedule, *marginal, steps=steps).value
        return value, 1, steps + 1
    if method == "LEAD":
        steps = numerics["aux_refined_steps" if fine else "aux_steps"]
        result = leading(model, schedule, z, steps=steps)
        return result.value, result.nfe, 4 * steps
    if method == "DIRECT_N":
        result = euler(model, schedule, z, n_steps)
        _, squared_error, failed = _endpoint_error(result, reference)
        value = np.inf if np.any(failed) else np.mean(squared_error)
        return value, result.nfe, 0
    raise ValueError(f"Unknown GMM objective {method}")


def _peak_rss_mib():
    """Process-wide maximum resident memory, including the imported runtime."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class MemoryCounters(ctypes.Structure):
            _fields_ = [
                ("size", wintypes.DWORD),
                ("page_fault_count", wintypes.DWORD),
                ("peak_working_set", ctypes.c_size_t),
                ("other", ctypes.c_size_t * 7),
            ]

        handle = ctypes.windll.kernel32.GetCurrentProcess
        handle.restype = wintypes.HANDLE
        measure = ctypes.windll.psapi.GetProcessMemoryInfo
        measure.argtypes = (wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD)
        counters = MemoryCounters()
        counters.size = ctypes.sizeof(counters)
        return counters.peak_working_set / 2**20 if measure(handle(), ctypes.byref(counters), counters.size) else None

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 2**10)
