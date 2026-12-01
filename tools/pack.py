"""Tách trọng số ONNX ra tệp ngoài, lưu trọng số float32 dưới dạng float16 để giảm một nửa dung lượng tải về.
Trình duyệt sẽ đổi lại về float32 trước khi chạy (độ chính xác gần như không đổi)."""
import onnx, numpy as np, json, os, sys
from onnx import numpy_helper
src = "yolo26_rac.onnx"
m = onnx.load(src)
onnx.save_model(m, "web.onnx", save_as_external_data=True, all_tensors_to_one_file=True, location="web.onnx.data", size_threshold=1024)
g = onnx.load("web.onnx", load_external_data=False)
raw = open("web.onnx.data", "rb").read()
segs, out, total = [], bytearray(), len(raw)
items = []
for t in g.graph.initializer:
    if t.data_location != onnx.TensorProto.EXTERNAL: continue
    kv = {e.key: e.value for e in t.external_data}
    items.append((int(kv.get("offset", 0)), int(kv["length"]), t.data_type, t.name))
items.sort()
pos = 0
for off, ln, dt, name in items:
    if off > pos:  # khoảng đệm giữa các tensor
        segs.append([pos, off - pos, 0]); out += raw[pos:off]
    chunk = raw[off:off + ln]
    if dt == onnx.TensorProto.FLOAT:
        f16 = np.frombuffer(chunk, np.float32).astype(np.float16).tobytes()
        segs.append([off, ln, 1]); out += f16
    else:
        segs.append([off, ln, 0]); out += chunk
    pos = off + ln
if pos < total: segs.append([pos, total - pos, 0]); out += raw[pos:]
open("web.f16.bin", "wb").write(out)
json.dump({"total": total, "segments": segs}, open("web.f16.json", "w"))
print("onnx graph", os.path.getsize("web.onnx"), "data", total, "packed", len(out), "segments", len(segs))
# Tạo bản float32 khôi phục từ float16 để kiểm tra độ chính xác
rec = bytearray(total); p = 0
for off, ln, kind in segs:
    if kind == 1:
        n = ln // 4; rec[off:off + ln] = np.frombuffer(out[p:p + 2 * n], np.float16).astype(np.float32).tobytes(); p += 2 * n
    else:
        rec[off:off + ln] = out[p:p + ln]; p += ln
os.makedirs("rec", exist_ok=True)
open("rec/web.onnx.data", "wb").write(rec)
import shutil; shutil.copy("web.onnx", "rec/web.onnx")
