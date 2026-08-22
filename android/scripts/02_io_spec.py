"""Print exact ONNX I/O specs for every model we are shipping."""
import os
import sys

import onnxruntime as ort

for path in sys.argv[1:]:
    print('=' * 78)
    print(path)
    print(f'  size: {os.path.getsize(path)/1e6:.2f} MB')
    so = ort.SessionOptions()
    so.log_severity_level = 3
    s = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
    m = s.get_modelmeta()
    print(f'  producer={m.producer_name!r} domain={m.domain!r} '
          f'version={m.version} graph={m.graph_name!r}')
    if m.custom_metadata_map:
        print(f'  metadata={m.custom_metadata_map}')
    for i in s.get_inputs():
        print(f'  IN  name={i.name!r} shape={i.shape} type={i.type}')
    for o in s.get_outputs():
        print(f'  OUT name={o.name!r} shape={o.shape} type={o.type}')
