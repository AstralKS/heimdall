"""Modal connectivity smoke test -- step 0.5's remaining half.

Proves three things before any heavy job is written, because each is a separate failure mode:
  1. auth      -- the ~/.modal.toml profile actually authenticates from this machine
  2. remote    -- a container runs OUR code and returns a value
  3. GPU + cv2 -- torch sees CUDA and OpenCV imports in the image (the two things every
                  later job in this project depends on, and the two that break silently)

Usage:
    modal run notebooks/modal/hello.py
"""
import modal

IMAGE = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "opencv-python-headless", "numpy"))
app = modal.App("signal2-hello", image=IMAGE)


@app.function()
def cpu_hello(x: int) -> dict:
    import platform
    return {"echo": x * 2, "python": platform.python_version(),
            "machine": platform.machine()}


@app.function(gpu="T4", timeout=300)
def gpu_probe() -> dict:
    import cv2
    import numpy as np
    import torch
    out = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
           "cv2": cv2.__version__}
    if torch.cuda.is_available():
        out["gpu"] = torch.cuda.get_device_name(0)
        out["vram_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
        # a real matmul, so this proves compute works and not just that the driver loaded
        a = torch.randn(2048, 2048, device="cuda")
        out["matmul_ok"] = bool(torch.isfinite(a @ a).all().item())
    # prove OpenCV can actually decode/resize on this image too
    out["cv2_resize_ok"] = cv2.resize(np.zeros((64, 64, 3), np.uint8), (16, 16)).shape == (16, 16, 3)
    return out


@app.local_entrypoint()
def main() -> None:
    print("[1] cpu :", cpu_hello.remote(21))
    print("[2] gpu :", gpu_probe.remote())
