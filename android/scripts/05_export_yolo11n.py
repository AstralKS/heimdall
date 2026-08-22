"""Task 5: export yolo11n.pt -> ONNX at a phone-friendly imgsz as a fallback
person detector, then print its raw I/O spec."""
import os
import shutil
import time

import numpy as np
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ASSETS = os.path.join(ROOT, 'android', 'app', 'src', 'main', 'assets')
os.environ.setdefault('YOLO_CONFIG_DIR',
                      'C:/Users/kaush/Downloads/Dristi/.cache/ultralytics')
os.environ['YOLO_AUTOINSTALL'] = 'false'

from ultralytics import YOLO  # noqa: E402

src = os.path.join(ROOT, 'yolo11n.pt')
print(f'source {src} ({os.path.getsize(src)} B)')
m = YOLO(src)
p = m.export(format='onnx', imgsz=320, simplify=True, opset=17, dynamic=False,
             nms=False, device='cpu')
print('exported ->', p)
dst = os.path.join(ASSETS, 'yolo11n_320.onnx')
shutil.move(p, dst)
print(f'{dst}  {os.path.getsize(dst)/1e6:.2f} MB')

so = ort.SessionOptions()
so.log_severity_level = 3
so.intra_op_num_threads = 4
s = ort.InferenceSession(dst, so, providers=['CPUExecutionProvider'])
md = s.get_modelmeta()
print('metadata:', md.custom_metadata_map)
for i in s.get_inputs():
    print('  IN ', i.name, i.shape, i.type)
for o in s.get_outputs():
    print('  OUT', o.name, o.shape, o.type)

x = np.random.rand(1, 3, 320, 320).astype(np.float32)
out = s.run(None, {s.get_inputs()[0].name: x})[0]
print('  out shape', out.shape, 'value ranges: box',
      float(out[0, :4].min()), float(out[0, :4].max()),
      ' cls', float(out[0, 4:].min()), float(out[0, 4:].max()))
t0 = time.perf_counter()
for _ in range(10):
    s.run(None, {s.get_inputs()[0].name: x})
print(f'  latency: {(time.perf_counter()-t0)/10*1000:.1f} ms (desktop CPU, 4 threads)')
