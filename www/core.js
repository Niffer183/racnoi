/* Lõi nhận dạng rác (YOLO26s, 6 loại) – chạy được cả trong trình duyệt lẫn Node.
   Làm giống App.py: letterbox kiểu Ultralytics, NMS theo loại, quét kỹ chia ô, lọc khung bất thường. */
(function (root) {
  const CLASSES = [
    { key: "plastic_bottle", vi: "Chai nhựa", color: "#2563eb" },
    { key: "plastic_bag", vi: "Túi nilon & bao bì", color: "#ea580c" },
    { key: "metal_can", vi: "Lon & kim loại", color: "#7c3aed" },
    { key: "cup_box_foam", vi: "Ly, hộp nhựa & xốp", color: "#db2777" },
    { key: "wood", vi: "Gỗ, cành cây", color: "#a16207" },
    { key: "other_trash", vi: "Rác khác", color: "#0f766e" },
  ];
  const LEVELS = [
    { max: 0, key: "clean", name: "Sạch sẽ", color: "#15803d", msg: "Khu vực mặt nước sạch sẽ, không ghi nhận rác thải trôi nổi." },
    { max: 3, key: "low", name: "Ô nhiễm nhẹ", color: "#a16207", msg: "Phát hiện rác trôi nổi rải rác. Nên thu gom sớm để tránh dồn ứ." },
    { max: 7, key: "medium", name: "Ô nhiễm trung bình", color: "#c2410c", msg: "Mật độ rác đáng kể. Cần bố trí thuyền vớt rác hoặc phao chắn thu gom." },
    { max: Infinity, key: "high", name: "Ô nhiễm nghiêm trọng", color: "#b91c1c", msg: "Rác dày đặc, nguy cơ tắc dòng chảy và ô nhiễm sinh thái. Cần thu gom ngay." },
  ];
  const TILE = 640, TILE_OVERLAP = 0.25, TILE_IMGSZ = 960, TILE_MIN_SIDE = 900, TILE_MAX_SIDE = 2048;

  const level = (n) => LEVELS.find((l) => n <= l.max);
  // round() của Python (làm tròn về số chẵn khi đúng .5)
  function pyRound(x) {
    const f = Math.floor(x), d = x - f;
    if (Math.abs(d - 0.5) < 1e-9) return f % 2 === 0 ? f : f + 1;
    return Math.round(x);
  }
  function autoSize(w, h, maxSize) {
    return Math.min(maxSize, Math.max(320, Math.ceil(Math.max(w, h) / 32) * 32));
  }

  // Ảnh: {data: RGBA Uint8(Clamped)Array, width, height}. Trả về tensor NCHW float32 0..1 (RGB)
  function letterbox(img, sz) {
    const { width: w, height: h, data } = img;
    const r = Math.min(sz / h, sz / w);
    const nw = Math.max(pyRound(w * r), 1), nh = Math.max(pyRound(h * r), 1);
    const dw = ((sz - nw) % 32) / 2, dh = ((sz - nh) % 32) / 2;
    const top = pyRound(dh - 0.1), bottom = pyRound(dh + 0.1), left = pyRound(dw - 0.1), right = pyRound(dw + 0.1);
    const W = nw + left + right, H = nh + top + bottom, plane = W * H;
    const t = new Float32Array(3 * plane).fill(114 / 255);
    const fx = w / nw, fy = h / nh;
    const x0 = new Int32Array(nw), x1 = new Int32Array(nw), wx = new Float32Array(nw);
    for (let x = 0; x < nw; x++) {
      let sx = (x + 0.5) * fx - 0.5; if (sx < 0) sx = 0;
      let i = Math.floor(sx); if (i > w - 1) i = w - 1;
      x0[x] = i; x1[x] = Math.min(i + 1, w - 1); wx[x] = sx - i > 1 ? 1 : sx - i;
    }
    for (let y = 0; y < nh; y++) {
      let sy = (y + 0.5) * fy - 0.5; if (sy < 0) sy = 0;
      let j = Math.floor(sy); if (j > h - 1) j = h - 1;
      const j1 = Math.min(j + 1, h - 1), wy = Math.min(1, sy - j);
      const r0 = j * w * 4, r1 = j1 * w * 4, o = (y + top) * W + left;
      for (let x = 0; x < nw; x++) {
        const a = r0 + x0[x] * 4, b = r0 + x1[x] * 4, c = r1 + x0[x] * 4, d = r1 + x1[x] * 4, u = wx[x];
        for (let ch = 0; ch < 3; ch++) {
          const top_ = data[a + ch] + (data[b + ch] - data[a + ch]) * u;
          const bot_ = data[c + ch] + (data[d + ch] - data[c + ch]) * u;
          t[ch * plane + o + x] = (top_ + (bot_ - top_) * wy) / 255;
        }
      }
    }
    return { tensor: t, W, H, r, left, top };
  }

  function iouOf(a, b) {
    const iw = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), ih = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
    if (iw <= 0 || ih <= 0) return 0;
    const inter = iw * ih;
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
  }
  // NMS tham lam; agnostic=false thì chỉ so các khung cùng loại (như Ultralytics)
  function nms(boxes, iou, agnostic, maxDet = 300) {
    boxes.sort((a, b) => b[4] - a[4]);
    const keep = [];
    for (const b of boxes) {
      let ok = true;
      for (const k of keep) if ((agnostic || k[5] === b[5]) && iouOf(k, b) > iou) { ok = false; break; }
      if (ok) { keep.push(b); if (keep.length >= maxDet) break; }
    }
    return keep;
  }
  // Giải mã đầu ra [1, 4+nc, N] → khung trên ảnh gốc của lần chạy
  function decode(out, dims, lb, conf, iou, w, h) {
    const nc = dims[1] - 4, N = dims[2], c = [];
    for (let i = 0; i < N; i++) {
      let best = 0, k = -1;
      for (let j = 0; j < nc; j++) { const s = out[(4 + j) * N + i]; if (s > best) { best = s; k = j; } }
      if (best <= conf) continue;
      const cx = out[i], cy = out[N + i], bw = out[2 * N + i], bh = out[3 * N + i];
      c.push([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, best, k]);
    }
    const kept = nms(c, iou, false);
    for (const b of kept) {
      b[0] = Math.min(Math.max((b[0] - lb.left) / lb.r, 0), w); b[2] = Math.min(Math.max((b[2] - lb.left) / lb.r, 0), w);
      b[1] = Math.min(Math.max((b[1] - lb.top) / lb.r, 0), h); b[3] = Math.min(Math.max((b[3] - lb.top) / lb.r, 0), h);
    }
    return kept;
  }
  function crop(img, x, y, cw, ch) {
    const out = new Uint8ClampedArray(cw * ch * 4);
    for (let r = 0; r < ch; r++) out.set(img.data.subarray(((y + r) * img.width + x) * 4, ((y + r) * img.width + x + cw) * 4), r * cw * 4);
    return { data: out, width: cw, height: ch };
  }
  function suppressContained(d, ratio = 0.8) {
    if (d.length < 2) return d;
    d.sort((a, b) => b[4] - a[4]);
    const keep = [];
    for (const b of d) {
      const a = Math.max(1e-6, (b[2] - b[0]) * (b[3] - b[1]));
      let ok = true;
      for (const k of keep) {
        if (k[5] !== b[5]) continue;
        const iw = Math.max(0, Math.min(b[2], k[2]) - Math.max(b[0], k[0])), ih = Math.max(0, Math.min(b[3], k[3]) - Math.max(b[1], k[1]));
        if ((iw * ih) / a > ratio) { ok = false; break; }
      }
      if (ok) keep.push(b);
    }
    return keep;
  }

  /* run(tensor, W, H) → Promise<{data: Float32Array, dims}> do nền tảng cung cấp (onnxruntime-web).
     img: ảnh làm việc (cạnh dài ≤ 2048). origW/origH: kích thước ảnh gốc (để chọn cỡ ảnh như App). */
  async function detect(run, img, opts = {}) {
    const conf = opts.conf ?? 0.3, iou = opts.iou ?? 0.5, deep = !!opts.deep, maxSize = opts.maxSize ?? 1280;
    const origW = opts.origW ?? img.width, origH = opts.origH ?? img.height, onProgress = opts.onProgress || (() => {});
    const w = img.width, h = img.height;
    const t0 = Date.now();
    const pass = async (im, sz) => {
      const lb = letterbox(im, sz);
      const o = await run(lb.tensor, lb.W, lb.H);
      return decode(o.data, o.dims, lb, conf, iou, im.width, im.height);
    };
    const sz = opts.fixedSize || autoSize(origW, origH, maxSize);
    let parts = await pass(img, sz), n = 1;
    if (deep) {
      const jobs = [];
      if (sz > 800) jobs.push({ extra: 640 });
      if (Math.max(origW, origH) > TILE_MIN_SIDE) {
        // ảnh làm việc đã được thu về ≤ 2048 như App (TILE_MAX_SIDE)
        const step = Math.floor(TILE * (1 - TILE_OVERLAP));
        const ys = [], xs = [];
        for (let y = 0; y <= Math.max(h - TILE, 0); y += step) ys.push(y);
        for (let x = 0; x <= Math.max(w - TILE, 0); x += step) xs.push(x);
        if (!ys.length) ys.push(0); if (!xs.length) xs.push(0);
        if (ys[ys.length - 1] + TILE < h) ys.push(h - TILE);
        if (xs[xs.length - 1] + TILE < w) xs.push(w - TILE);
        for (const y of ys) for (const x of xs) jobs.push({ x, y });
      }
      for (let k = 0; k < jobs.length; k++) {
        onProgress((k + 1) / (jobs.length + 1));
        const j = jobs[k];
        if (j.extra) { parts = parts.concat(await pass(img, j.extra)); n++; continue; }
        const cw = Math.min(TILE, w - j.x), ch = Math.min(TILE, h - j.y);
        const tb = await pass(crop(img, j.x, j.y, cw, ch), TILE_IMGSZ);
        for (const b of tb) {
          if (Math.max(b[2] - b[0], b[3] - b[1]) > TILE * 0.5) continue;
          parts.push([b[0] + j.x, b[1] + j.y, b[2] + j.x, b[3] + j.y, b[4], b[5]]);
        }
        n++;
      }
    }
    let d = parts;
    if (n > 1 && d.length) d = suppressContained(nms(d, iou, true, 10000));
    d = filterBoxes(d, w, h);
    onProgress(1);
    return { boxes: d, passes: n, ms: Date.now() - t0, size: sz };
  }
  // Bỏ khung bất thường như App.py: quá to (> 35% ảnh), quá dẹt (tỉ lệ > 5), quá nhỏ
  function filterBoxes(d, w, h) {
    const minSide = Math.max(4, 0.008 * Math.max(w, h));
    return d.filter((b) => {
      const bw = b[2] - b[0], bh = b[3] - b[1];
      if ((bw * bh) / (w * h) * 100 > 35) return false;
      if (bh > 0 && bw / bh > 5) return false;
      if (bw > 0 && bh / bw > 5) return false;
      return Math.max(bw, bh) >= minSide;
    }).sort((a, b) => b[4] - a[4]);
  }
  function summarize(boxes) {
    const counts = CLASSES.map(() => 0);
    for (const b of boxes) counts[b[5]]++;
    return { total: boxes.length, counts, level: level(boxes.length) };
  }
  const api = { CLASSES, LEVELS, level, autoSize, letterbox, decode, nms, detect, summarize, filterBoxes, TILE_MAX_SIDE };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.RacCore = api;
})(typeof self !== "undefined" ? self : this);
