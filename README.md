# Rác Nổi – phát hiện rác thải nổi trên mặt nước

Ứng dụng điện thoại của đồ án *Phát hiện rác thải nổi trên mặt nước bằng mô hình học sâu YOLO26*.
Mô hình **YOLO26s** (6 loại rác: chai nhựa; túi nilon & bao bì; lon & kim loại; ly, hộp nhựa & xốp; gỗ, cành cây; rác khác)
chạy ngay trên điện thoại bằng onnxruntime-web (CPU nhiều luồng, hoặc GPU qua WebGPU nếu máy hỗ trợ) — ảnh và video không gửi lên máy chủ.
Khi cần nhanh hơn, app có thể gửi việc nhận dạng sang **thiết bị biên** (Raspberry Pi) trong cùng mạng Wi-Fi: xem [`edge/README.md`](edge/README.md).

## Tải ứng dụng

- **Android (APK):** vào mục **Releases** của repo này, tải `RacNoi.apk` về điện thoại rồi mở để cài.
- **Trang web (mọi điện thoại):** https://niffer183.github.io/racnoi/ ; trên Android chọn *Thêm vào màn hình chính*, trên iPhone chọn *Chia sẻ → Thêm vào MH chính*.

## Chức năng

- Chụp ảnh, chọn một hoặc nhiều ảnh, camera trực tiếp (trong APK và trang web).
- Video: phát cả video, AI nhận dạng liên tục và khung rác chạy theo suốt video; biểu đồ số rác theo thời gian của cả video; lưu video kết quả MP4 dựng lại từng khung hình nên luôn đúng tốc độ video gốc dù điện thoại nhanh hay chậm (có thêm chế độ chậm ½).
- Nơi chạy AI: điện thoại (tự chọn GPU hoặc CPU) hoặc thiết bị biên Raspberry Pi (`edge/`).
- Khung màu theo loại rác, mức độ ô nhiễm theo số vật thể (0 · 1–3 · 4–7 · trên 7), thống kê thành phần rác.
- Độ nhạy 0,20 / 0,30 / 0,50; độ phân giải 640 / 960 / 1280; chế độ *Quét kỹ* chia ảnh lớn thành ô 640.
- Lưu ảnh kết quả và bảng CSV.

## Kết quả mô hình (tập kiểm thử độc lập, 65 ảnh / 211 vật thể)

| Chỉ số | Giá trị |
|---|---|
| mAP50 (6 loại) | 0,478 |
| mAP50-95 | 0,328 |
| Gán đúng loại (trong các vật thể tìm đúng vị trí) | 86% |

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `www/` | Ứng dụng web (cũng là mã đưa vào APK) |
| `www/core.js` | Lõi nhận dạng: letterbox kiểu Ultralytics, NMS, quét kỹ, lọc khung — giống `App.py` |
| `www/model/` | Đồ thị ONNX + trọng số float16 (đuôi `.wasm` chỉ để máy chủ web phục vụ đúng kiểu) |
| `www/coi-sw.js` | Service worker thêm COOP/COEP để trang web chạy AI nhiều luồng |
| `edge/` | Chương trình thiết bị biên cho Raspberry Pi (`racnoi_edge.py`) và hướng dẫn cài |
| `tools/pack.py` | Xuất trọng số float16 từ tệp ONNX |
| `android-assets/` | Biểu tượng ứng dụng Android |
| `.github/workflows/build.yml` | Tự dựng APK (Capacitor 6) và đăng trang web mỗi lần đẩy mã |

Mô hình được huấn luyện bằng Ultralytics YOLO26 (giấy phép AGPL-3.0).
