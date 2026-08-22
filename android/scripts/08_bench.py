"""Isolated single-session benchmark (one model per process, no thread
contention). Usage: 08_bench.py <onnx> <threads> [batch]"""
import os
import sys
import time

import numpy as np
import onnxruntime as ort

p, threads = sys.argv[1], int(sys.argv[2])
batch = int(sys.argv[3]) if len(sys.argv) > 3 else 1
so = ort.SessionOptions()
so.log_severity_level = 3
so.intra_op_num_threads = threads
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
s = ort.InferenceSession(p, so, providers=['CPUExecutionProvider'])
i = s.get_inputs()[0]
shape = [batch if isinstance(d, str) or d is None else d for d in i.shape]
x = np.random.rand(*shape).astype(np.float32)
feed = {i.name: x}
for _ in range(3):
    s.run(None, feed)
n = 20
t0 = time.perf_counter()
for _ in range(n):
    s.run(None, feed)
ms = (time.perf_counter() - t0) / n * 1000
print(f'{os.path.basename(p):46s} shape={tuple(shape)} threads={threads} '
      f'{ms:7.1f} ms  ({1000/ms:5.1f} inf/s)')
