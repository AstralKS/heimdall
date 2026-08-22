"""Task 4: try exporting 6DRepNet (SixDRepNet, RepVGG-B1g2 deploy) to ONNX and
measure the cost. Also int8-quantise it to see whether that rescues the size.
"""
import os
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'android', 'verify')
os.makedirs(OUT, exist_ok=True)
CKPT = ('C:/Users/kaush/.cache/huggingface/hub/models--osanseviero--'
        '6DRepNet_300W_LP_AFLW2000/snapshots/'
        '45331224e5c723b4ebeea0e1dc212c6e2236a552/model.pth')
print('ckpt', CKPT, os.path.getsize(CKPT), 'bytes')

from sixdrepnet import SixDRepNet          # noqa: E402
import sixdrepnet.utils as U               # noqa: E402

net = SixDRepNet(gpu_id=-1, dict_path=CKPT).model.eval()
n_params = sum(p.numel() for p in net.parameters())
print(f'params: {n_params/1e6:.2f} M  -> fp32 weights {n_params*4/1e6:.1f} MB')

x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    R = net(x)
print('torch output:', tuple(R.shape), R.dtype)

fp32 = os.path.join(OUT, 'sixdrepnet_224_rotmat.onnx')
torch.onnx.export(net, (x,), fp32, input_names=['input'],
                  output_names=['rotmat'],
                  dynamic_axes={'input': {0: 'batch'}, 'rotmat': {0: 'batch'}},
                  opset_version=17, dynamo=False)
print(f'onnx fp32: {os.path.getsize(fp32)/1e6:.1f} MB')

# parity check torch vs onnxruntime
import onnxruntime as ort                  # noqa: E402
so = ort.SessionOptions()
so.log_severity_level = 3
s = ort.InferenceSession(fp32, so, providers=['CPUExecutionProvider'])
for i in s.get_inputs():
    print('  IN ', i.name, i.shape, i.type)
for o in s.get_outputs():
    print('  OUT', o.name, o.shape, o.type)
ro = s.run(['rotmat'], {'input': x.numpy()})[0]
print(f'  max |onnx - torch| = {np.abs(ro - R.numpy()).max():.2e}')
eul = U.compute_euler_angles_from_rotation_matrices(torch.from_numpy(ro)) * 180 / np.pi
print('  euler(p,y,r) from onnx rotmat:', eul.numpy().round(2))

t0 = time.perf_counter()
for _ in range(5):
    s.run(['rotmat'], {'input': x.numpy()})
print(f'  latency 1x224x224: {(time.perf_counter()-t0)/5*1000:.1f} ms (desktop ARM64 CPU)')

# dynamic int8 quantisation -- best case for shrinking a Conv-heavy RepVGG
try:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    q = os.path.join(OUT, 'sixdrepnet_224_rotmat_int8.onnx')
    quantize_dynamic(fp32, q, weight_type=QuantType.QInt8)
    print(f'onnx int8 (dynamic): {os.path.getsize(q)/1e6:.1f} MB')
    sq = ort.InferenceSession(q, so, providers=['CPUExecutionProvider'])
    rq = sq.run(['rotmat'], {'input': x.numpy()})[0]
    eq = U.compute_euler_angles_from_rotation_matrices(torch.from_numpy(rq)) * 180 / np.pi
    print('  euler from int8:', eq.numpy().round(2),
          ' delta vs fp32:', (eq - eul).numpy().round(2))
    t0 = time.perf_counter()
    for _ in range(5):
        sq.run(['rotmat'], {'input': x.numpy()})
    print(f'  int8 latency: {(time.perf_counter()-t0)/5*1000:.1f} ms')
except Exception as e:  # noqa: BLE001
    print('int8 quantisation failed:', type(e).__name__, e)
