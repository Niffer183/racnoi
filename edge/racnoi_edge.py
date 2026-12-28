#!/usr/bin/env python3
"""Rác Nổi – chương trình chạy trên thiết bị biên (Raspberry Pi 4/5, hoặc máy tính).

App Rác Nổi trên điện thoại gửi ảnh/khung hình JPEG qua Wi-Fi nội bộ; chương trình này chạy
mô hình YOLO26s (cùng tệp ONNX với app) và trả lại danh sách khung rác dạng JSON.
Cách xử lý giống hệt app (core.js) và App.py: letterbox kiểu Ultralytics, NMS theo từng loại,
quét kỹ chia ô 640, lọc khung bất thường.

Chạy:  python3 racnoi_edge.py            (mặc định cổng 8765)
Cần:   pip install -r requirements.txt   (numpy, onnxruntime, opencv-python-headless)
"""
import argparse
import json
import math
import os
import platform
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import onnxruntime as ort

VERSION = "1.0"
HERE = Path(__file__).resolve().parent
CLASSES = ["Chai nhựa", "Túi nilon & bao bì", "Lon & kim loại", "Ly, hộp nhựa & xốp", "Gỗ, cành cây", "Rác khác"]
TILE, TILE_OVERLAP, TILE_IMGSZ, TILE_MIN_SIDE, TILE_MAX_SIDE = 640, 0.25, 960, 900, 2048
MAX_BODY = 30 * 1024 * 1024


# ---------------------------------------------------------------- mô hình
def build_model(model_dir: Path, src_dir: Path) -> Path:
    """Dựng lại tệp ONNX float32 từ các tệp của app (trọng số float16 đã nén trong www/model)."""
    man = json.loads((src_dir / "weights.json").read_text(encoding="utf-8"))
    onnx_path = model_dir / "yolo26_rac.onnx"
    data_path = model_dir / man["externalPath"]
    stamp = model_dir / "version.txt"
    if onnx_path.exists() and data_path.exists() and stamp.exists() and stamp.read_text().strip() == man["version"]:
        return onnx_path
    print("Đang dựng mô hình từ", src_dir, "…", flush=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    packed = b"".join((src_dir / f).read_bytes() for f in man["parts"])
    if len(packed) != man["packedBytes"]:
        raise SystemExit("Tệp trọng số không đủ dung lượng: có %d, cần %d byte" % (len(packed), man["packedBytes"]))
    out = np.zeros(man["total"], dtype=np.uint8)
    p = 0
    for off, length, kind in man["segments"]:
        if kind == 1:  # float32 lưu thành float16
            n = length // 4
            f32 = np.frombuffer(packed, dtype=np.float16, count=n, offset=p).astype(np.float32)
            out[off:off + length] = f32.view(np.uint8)
            p += 2 * n
        else:
            out[off:off + length] = np.frombuffer(packed, dtype=np.uint8, count=length, offset=p)
            p += length
    data_path.write_bytes(out.tobytes())
    onnx_path.write_bytes((src_dir / man["graph"]).read_bytes())
    stamp.write_text(man["version"])
    return onnx_path


class Model:
    def __init__(self, path: Path, threads: int):
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(str(path), sess_options=so, providers=providers)
        self.provider = self.sess.get_providers()[0]
        self.lock = threading.Lock()
        self.infer_ms = 0.0

    def run(self, tensor: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        out = self.sess.run(["output0"], {"images": tensor})[0]
        self.infer_ms += (time.perf_counter() - t0) * 1000
        return out


# ---------------------------------------------------------------- xử lý giống core.js / App.py
def auto_size(w, h, max_size):
    return min(max_size, max(320, math.ceil(max(w, h) / 32) * 32))


def letterbox(img, sz):
    """LetterBox(auto=True, stride=32) của Ultralytics. img: RGB uint8 HxWx3."""
    h, w = img.shape[:2]
    r = min(sz / h, sz / w)
    nw, nh = max(round(w * r), 1), max(round(h * r), 1)  # round() của Python = làm tròn về số chẵn
    dw, dh = ((sz - nw) % 32) / 2, ((sz - nh) % 32) / 2
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    t = np.ascontiguousarray(img.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return t, r, left, top


def iou_one(b, others):
    iw = np.minimum(b[2], others[:, 2]) - np.maximum(b[0], others[:, 0])
    ih = np.minimum(b[3], others[:, 3]) - np.maximum(b[1], others[:, 1])
    inter = np.where((iw > 0) & (ih > 0), iw * ih, 0.0)
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    area_o = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return np.where(inter > 0, inter / (area_b + area_o - inter), 0.0)


def nms(d, iou, agnostic, max_det=300):
    """NMS tham lam như core.js. d: mảng (n,6) [x1,y1,x2,y2,điểm,loại]."""
    if len(d) == 0:
        return d
    d = d[np.argsort(-d[:, 4], kind="stable")]
    keep = []
    for i in range(len(d)):
        if keep:
            k = d[keep]
            if not agnostic:
                k = k[k[:, 5] == d[i, 5]]
            if len(k) and np.any(iou_one(d[i], k) > iou):
                continue
        keep.append(i)
        if len(keep) >= max_det:
            break
    return d[keep]


def decode(out, r, left, top, conf, iou, w, h):
    p = out[0]  # (4+nc, N)
    scores = p[4:]
    cls = scores.argmax(0)
    best = scores[cls, np.arange(p.shape[1])]
    m = best > conf
    if not np.any(m):
        return np.zeros((0, 6), dtype=np.float64)
    cx, cy, bw, bh = (p[i, m].astype(np.float64) for i in range(4))
    d = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, best[m].astype(np.float64), cls[m].astype(np.float64)], 1)
    d = nms(d, iou, False)
    d[:, [0, 2]] = np.clip((d[:, [0, 2]] - left) / r, 0, w)
    d[:, [1, 3]] = np.clip((d[:, [1, 3]] - top) / r, 0, h)
    return d


def suppress_contained(d, ratio=0.8):
    if len(d) < 2:
        return d
    d = d[np.argsort(-d[:, 4], kind="stable")]
    keep = []
    for i in range(len(d)):
        b = d[i]
        a = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
        ok = True
        for j in keep:
            k = d[j]
            if k[5] != b[5]:
                continue
            iw = max(0.0, min(b[2], k[2]) - max(b[0], k[0]))
            ih = max(0.0, min(b[3], k[3]) - max(b[1], k[1]))
            if iw * ih / a > ratio:
                ok = False
                break
        if ok:
            keep.append(i)
    return d[keep]


def filter_boxes(d, w, h):
    """Bỏ khung bất thường như App.py: quá to (> 35% ảnh), quá dẹt (tỉ lệ > 5), quá nhỏ."""
    if len(d) == 0:
        return d
    min_side = max(4, 0.008 * max(w, h))
    bw, bh = d[:, 2] - d[:, 0], d[:, 3] - d[:, 1]
    ok = (bw * bh) / (w * h) * 100 <= 35
    ok &= ~((bh > 0) & (bw / np.maximum(bh, 1e-9) > 5))
    ok &= ~((bw > 0) & (bh / np.maximum(bw, 1e-9) > 5))
    ok &= np.maximum(bw, bh) >= min_side
    d = d[ok]
    return d[np.argsort(-d[:, 4], kind="stable")]


def detect(model, img, conf=0.3, iou=0.5, deep=False, max_size=1280, orig_w=None, orig_h=None, fixed=None):
    h, w = img.shape[:2]
    orig_w, orig_h = orig_w or w, orig_h or h

    def one(im, sz):
        t, r, left, top = letterbox(im, sz)
        return decode(model.run(t), r, left, top, conf, iou, im.shape[1], im.shape[0])

    sz = fixed or auto_size(orig_w, orig_h, max_size)
    parts, n = [one(img, sz)], 1
    if deep:
        jobs = []
        if sz > 800:
            jobs.append(("extra", 640))
        if max(orig_w, orig_h) > TILE_MIN_SIDE:
            step = math.floor(TILE * (1 - TILE_OVERLAP))
            ys = list(range(0, max(h - TILE, 0) + 1, step)) or [0]
            xs = list(range(0, max(w - TILE, 0) + 1, step)) or [0]
            if ys[-1] + TILE < h:
                ys.append(h - TILE)
            if xs[-1] + TILE < w:
                xs.append(w - TILE)
            jobs += [("tile", (x, y)) for y in ys for x in xs]
        for kind, v in jobs:
            if kind == "extra":
                parts.append(one(img, v))
            else:
                x, y = v
                tb = one(img[y:y + TILE, x:x + TILE], TILE_IMGSZ)
                if len(tb):
                    tb = tb[np.maximum(tb[:, 2] - tb[:, 0], tb[:, 3] - tb[:, 1]) <= TILE * 0.5]
                    tb[:, [0, 2]] += x
                    tb[:, [1, 3]] += y
                    parts.append(tb)
            n += 1
    d = np.concatenate(parts) if parts else np.zeros((0, 6))
    if n > 1 and len(d):
        d = suppress_contained(nms(d, iou, True, 10000))
    d = filter_boxes(d, w, h)
    return d, n, sz


# ---------------------------------------------------------------- máy chủ HTTP
def device_name():
    for p in ("/proc/device-tree/model", "/sys/firmware/devicetree/base/model"):
        try:
            return Path(p).read_text(errors="ignore").strip("\x00\n ")
        except OSError:
            pass
    return "%s %s" % (platform.system(), platform.machine())


def lan_ips():
    ips = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))  # không gửi gói nào, chỉ để biết địa chỉ trong mạng nội bộ
        ips.append(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip not in ips and not ip.startswith("127."):
                ips.append(ip)
    except OSError:
        pass
    return ips or ["127.0.0.1"]


STATS = {"n": 0, "ms": 0.0, "t0": time.time()}


def make_handler(model, info):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "RacNoiEdge/" + VERSION

        def log_message(self, fmt, *args):
            pass

        def cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Private-Network", "true")
            self.send_header("Access-Control-Max-Age", "86400")

        def reply(self, code, body, ctype="application/json; charset=utf-8"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, ensure_ascii=False).encode("utf-8")
            elif isinstance(body, str):
                body = body.encode("utf-8")
            self.send_response(code)
            self.cors()
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self.cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/health":
                return self.reply(200, {**info, "served": STATS["n"], "avg_ms": round(STATS["ms"] / max(1, STATS["n"]), 1)})
            if path in ("/", "/index.html"):
                return self.reply(200, status_page(info), "text/html; charset=utf-8")
            self.reply(404, {"error": "không có trang này"})

        def do_POST(self):
            u = urlparse(self.path)
            if u.path != "/detect":
                return self.reply(404, {"error": "không có trang này"})
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                return self.reply(413 if n > MAX_BODY else 400, {"error": "ảnh trống hoặc quá lớn"})
            body = self.rfile.read(n)
            q = {k: v[-1] for k, v in parse_qs(u.query).items()}
            t0 = time.perf_counter()
            img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return self.reply(400, {"error": "không đọc được ảnh (cần JPEG hoặc PNG)"})
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h0, w0 = img.shape[:2]
            s = min(1.0, TILE_MAX_SIDE / max(w0, h0))
            if s < 1:
                img = cv2.resize(img, (round(w0 * s), round(h0 * s)), interpolation=cv2.INTER_AREA)
            try:
                conf = float(q.get("conf", 0.2))
                iou = float(q.get("iou", 0.5))
                deep = q.get("deep", "0") in ("1", "true")
                max_size = int(q.get("size", 960))
                fixed = int(q["fixed"]) if q.get("fixed") else None
                ow = int(q["ow"]) if q.get("ow") else None
                oh = int(q["oh"]) if q.get("oh") else None
            except ValueError:
                return self.reply(400, {"error": "tham số không hợp lệ"})
            with model.lock:
                model.infer_ms = 0.0
                d, passes, sz = detect(model, img, conf, iou, deep, max_size, ow, oh, fixed)
                infer = model.infer_ms
            if s < 1 and len(d):
                d[:, :4] /= s
            ms = (time.perf_counter() - t0) * 1000
            STATS["n"] += 1
            STATS["ms"] += ms
            self.reply(200, {"boxes": [[round(float(v), 2) for v in b[:4]] + [round(float(b[4]), 4), int(b[5])] for b in d],
                             "passes": passes, "size": sz, "ms": round(ms, 1), "infer_ms": round(infer, 1), "w": w0, "h": h0})

    return Handler


def status_page(info):
    rows = "".join("<tr><th>%s</th><td>%s</td></tr>" % (k, v) for k, v in [
        ("Thiết bị", info["device"]), ("Bộ chạy", info["backend"]), ("Mô hình", info["model"]),
        ("Tốc độ đo khi khởi động", " · ".join("ảnh %s: %s ms" % (k, v) for k, v in info["bench"].items())),
        ("Đã xử lý", "%d ảnh" % STATS["n"])])
    addr = " hoặc ".join("<b>%s:%d</b>" % (ip, info["port"]) for ip in info["ips"])
    return ("<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            "<title>Rác Nổi – thiết bị biên</title><style>body{font:16px/1.5 system-ui,sans-serif;margin:24px;max-width:680px}"
            "th{text-align:left;padding:4px 12px 4px 0;color:#555}td{padding:4px 0}h1{font-size:22px}</style>"
            "<h1>Thiết bị biên Rác Nổi đang chạy ✅</h1><p>Trong app Rác Nổi: <i>Tùy chỉnh → Nơi chạy AI → Thiết bị biên</i>, "
            "nhập %s rồi bấm <i>Kết nối</i>.</p><table>%s</table>" % (addr, rows))


def main():
    ap = argparse.ArgumentParser(description="Rác Nổi – chương trình thiết bị biên")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4, help="số luồng CPU cho mô hình")
    ap.add_argument("--model", help="đường dẫn tệp .onnx (mặc định dựng từ ../www/model)")
    a = ap.parse_args()

    path = Path(a.model) if a.model else build_model(HERE / "model", HERE.parent / "www" / "model")
    model = Model(path, a.threads)
    backend = "onnxruntime %s · %s · %d luồng" % (ort.__version__, "GPU (CUDA)" if model.provider.startswith("CUDA") else "CPU", a.threads)
    print("Thiết bị:", device_name(), "|", backend, flush=True)

    # Khởi động và đo tốc độ bằng ảnh mẫu của app
    sample = HERE.parent / "www" / "samples" / "mat_nuoc_bo_ke.jpg"
    img = cv2.imread(str(sample)) if sample.exists() else None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else np.full((720, 1280, 3), 114, np.uint8)
    bench = {}
    for sz in (480, 640, 960):
        detect(model, img, 0.2, fixed=sz)
        t0 = time.perf_counter()
        k = 3 if sz < 960 else 2
        for _ in range(k):
            detect(model, img, 0.2, fixed=sz)
        bench[sz] = round((time.perf_counter() - t0) * 1000 / k)
        print("  ảnh %d: %d ms/lượt (≈ %.1f lượt/giây)" % (sz, bench[sz], 1000 / max(1, bench[sz])), flush=True)

    ips = lan_ips()
    info = {"app": "racnoi-edge", "version": VERSION, "device": device_name(), "backend": backend,
            "model": "YOLO26s · 6 loại rác", "classes": CLASSES, "bench": bench, "port": a.port, "ips": ips}
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(model, info))
    srv.daemon_threads = True
    print("\nĐã sẵn sàng. Trong app Rác Nổi: Tùy chỉnh → Nơi chạy AI → Thiết bị biên, nhập:", flush=True)
    for ip in ips:
        print("    %s:%d" % (ip, a.port), flush=True)
    print("(Mở http://%s:%d trên trình duyệt điện thoại để kiểm tra. Nhấn Ctrl+C để dừng.)\n" % (ips[0], a.port), flush=True)

    def report():
        last = 0
        while True:
            time.sleep(10)
            if STATS["n"] != last:
                print("%s  đã xử lý %d ảnh, trung bình %.0f ms/ảnh" % (time.strftime("%H:%M:%S"), STATS["n"], STATS["ms"] / max(1, STATS["n"])), flush=True)
                last = STATS["n"]
    threading.Thread(target=report, daemon=True).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("Đã dừng.")


if __name__ == "__main__":
    main()
