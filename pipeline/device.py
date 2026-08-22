"""One honest answer to "cuda:0 or cpu?" — by launching a kernel, not by reading a version number.

Every kernel in this repo currently opens with `os.environ["CUDA_VISIBLE_DEVICES"] = ""`, which
costs ~15x throughput, because of one specific measured failure: Kaggle hands out a T4 (sm_75) or a
P100 (sm_60) nondeterministically and the preinstalled torch is built for sm_70+, so on a P100 every
CUDA launch dies with `cudaErrorNoKernelImageForDevice` **while `torch.cuda.is_available()` still
returns True**. Two runs died that way. So `is_available()` is not a usable test, and neither is the
capability number on its own (a future image could ship a torch that lacks a cubin for a device that
*is* new enough). The only test that cannot lie is to launch something on the device and read the
result back on the host.

Two more traps this module exists to avoid:
  * torch is imported LAZILY inside the function. Callers need to `import device` before they have
    decided whether torch may be touched at all (and some run in processes where importing torch
    costs seconds or is outright absent), so importing this module must pull nothing.
  * CUDA errors are ASYNCHRONOUS. `a.matmul(b)` on a P100 returns a tensor happily; the error only
    surfaces at the next sync point. So the probe synchronises and copies a scalar back to the host.
    A probe that skips that step reports success on exactly the machine it was written to catch.
"""

from __future__ import annotations

CPU = "cpu"
_CACHE: dict[tuple, dict] = {}


def diagnose(min_capability: tuple[int, int] = (7, 0), _use_cache: bool = True) -> dict:
    """Resolve a torch device string and explain, in full, why.

    Returns a dict with `device` ("cuda:0" or "cpu"), `reason` (a short machine-greppable tag),
    `detail` (human text, including the verbatim exception when a launch failed), plus whatever was
    actually observed: torch version, CUDA build, device name, capability, device count.
    """
    key = (min_capability,)
    if _use_cache and key in _CACHE:
        return dict(_CACHE[key])

    d: dict = {"device": CPU, "reason": "", "detail": "", "min_capability": list(min_capability),
               "torch_version": None, "torch_cuda_build": None, "device_count": 0,
               "device_name": None, "capability": None, "matmul_ok": None}

    try:
        import torch                                    # lazy: see module docstring
    except Exception as e:                              # noqa: BLE001 — ImportError, but a broken
        d["reason"] = "no_torch"                        # install can raise almost anything
        d["detail"] = f"{type(e).__name__}: {e}"
        return _store(key, d)

    d["torch_version"] = torch.__version__
    d["torch_cuda_build"] = getattr(torch.version, "cuda", None)   # None on a cpu-only wheel

    # Wrapped: with a mismatched/absent driver `is_available()` itself can raise, and on some images
    # it emits a warning-and-False rather than throwing. Either way we want a reason, not a crash.
    try:
        avail = bool(torch.cuda.is_available())
        d["device_count"] = int(torch.cuda.device_count()) if avail else 0
    except Exception as e:                              # noqa: BLE001
        d["reason"] = "cuda_unavailable"
        d["detail"] = f"torch.cuda.is_available() raised {type(e).__name__}: {e}"
        return _store(key, d)
    if not avail or d["device_count"] < 1:
        d["reason"] = "cuda_unavailable"
        d["detail"] = "torch.cuda.is_available() is False" if not avail else "device_count == 0"
        return _store(key, d)

    try:
        d["device_name"] = torch.cuda.get_device_name(0)
        cap = tuple(torch.cuda.get_device_capability(0))
        d["capability"] = list(cap)
    except Exception as e:                              # noqa: BLE001
        d["reason"] = "capability_query_failed"
        d["detail"] = f"{type(e).__name__}: {e}"
        return _store(key, d)

    if cap < tuple(min_capability):
        # Necessary-but-not-sufficient gate, checked first only because it is free and gives a
        # clearer message than a raw cuda error would.
        d["reason"] = "capability_too_low"
        d["detail"] = (f"sm_{cap[0]}{cap[1]} < required sm_{min_capability[0]}{min_capability[1]} "
                       f"({d['device_name']})")
        return _store(key, d)

    try:
        # 64x64 is deliberate: big enough that torch dispatches a real cuBLAS/sgemm kernel rather
        # than a trivial path, small enough to be free. `.item()` forces a device->host copy, which
        # synchronises — without it an async launch failure would go unnoticed (see docstring).
        a = torch.randn(64, 64, device="cuda:0")
        s = float(a.matmul(a).sum().item())
        torch.cuda.synchronize()
        d["matmul_ok"] = True
        if s != s:                                      # NaN back from a "successful" launch
            d["reason"] = "matmul_returned_nan"
            d["detail"] = "64x64 matmul launched but produced NaN"
            return _store(key, d)
    except Exception as e:                              # noqa: BLE001
        d["matmul_ok"] = False
        d["reason"] = "matmul_failed"
        d["detail"] = f"{type(e).__name__}: {e}"        # verbatim: this is the evidence
        return _store(key, d)

    d["device"] = "cuda:0"
    d["reason"] = "ok"
    d["detail"] = (f"{d['device_name']} sm_{cap[0]}{cap[1]}, torch {d['torch_version']} "
                   f"(cuda {d['torch_cuda_build']}), 64x64 matmul verified")
    return _store(key, d)


def _store(key: tuple, d: dict) -> dict:
    _CACHE[key] = dict(d)
    return d


def pick_device(min_capability: tuple[int, int] = (7, 0)) -> str:
    """"cuda:0" if a real kernel launch on it succeeded, else "cpu". Never raises."""
    return diagnose(min_capability)["device"]


if __name__ == "__main__":
    import json

    d = diagnose()
    print(f"pick_device() -> {d['device']}   [{d['reason']}] {d['detail']}")
    print(json.dumps(d, indent=1))

    # The fallback path is the whole point of this module, so it is asserted, not assumed. An
    # impossible sm_990 forces the capability gate even on a machine where CUDA works perfectly,
    # so this assertion is meaningful on the GPU box too — not just on this cpu-only one.
    hi = diagnose((99, 0), _use_cache=False)
    print(f"\nfallback probe min_capability=(99,0) -> {hi['device']} "
          f"[{hi['reason']}] {hi['detail']}")
    assert hi["device"] == CPU, hi
    assert pick_device((99, 0)) == CPU

    assert d["device"] in (CPU, "cuda:0")
    assert d["reason"], "every decision must carry a reason"
    if d["device"] == "cuda:0":
        assert d["matmul_ok"] is True                   # cuda is only ever returned post-launch
    print("\nall assertions passed"
          + ("  (this box is cpu-only, so cpu IS the expected result here)"
             if d["device"] == CPU else ""))
