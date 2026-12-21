# Thiết bị biên Rác Nổi trên Raspberry Pi

Chương trình `racnoi_edge.py` biến Raspberry Pi (hoặc một máy tính bất kỳ) thành **thiết bị biên** cho app Rác Nổi:
điện thoại gửi ảnh, khung hình video và khung hình camera qua Wi-Fi, Pi chạy mô hình YOLO26s rồi trả kết quả về.
Pi dùng **đúng tệp mô hình và đúng cách xử lý** như app trên điện thoại (và App.py), nên kết quả giống nhau.

```
Điện thoại (app Rác Nổi) ── ảnh JPEG qua Wi-Fi ──▶ Raspberry Pi (racnoi_edge.py, cổng 8765)
          ▲                                                   │ YOLO26s (ONNX Runtime)
          └──────────── danh sách khung rác (JSON) ◀──────────┘
```

## Cần chuẩn bị

- Raspberry Pi 5 (khuyên dùng) hoặc Pi 4, RAM từ 4 GB, thẻ nhớ từ 16 GB.
- Hệ điều hành **Raspberry Pi OS 64-bit** (Bookworm hoặc mới hơn). Bản 32-bit không cài được ONNX Runtime.
- Pi và điện thoại **cùng một mạng Wi-Fi** (hoặc điện thoại phát Wi-Fi cho Pi bắt).
- Điện thoại cài app **Rác Nổi bản APK** (tải ở trang Releases của repo). Trang web `https://…github.io` bị trình duyệt chặn
  kết nối tới địa chỉ `http://` trong mạng nhà, nên chế độ thiết bị biên chỉ dùng được trong app APK.

## Cài đặt (làm một lần)

Mở Terminal trên Pi (hoặc SSH vào Pi) rồi chạy lần lượt:

```bash
sudo apt update && sudo apt install -y git python3-venv
git clone https://github.com/Niffer183/racnoi.git
cd racnoi/edge
python3 -m venv venv
. venv/bin/activate
pip install -r requirements.txt
```

## Chạy

```bash
cd ~/racnoi/edge
. venv/bin/activate
python racnoi_edge.py
```

Lần chạy đầu, chương trình tự dựng tệp mô hình từ thư mục `www/model` (khoảng 38 MB), đo tốc độ rồi in ra địa chỉ, ví dụ:

```
Thiết bị: Raspberry Pi 5 Model B Rev 1.0 | onnxruntime 1.x · CPU · 4 luồng
  ảnh 480: ... ms/lượt
  ảnh 640: ... ms/lượt
  ảnh 960: ... ms/lượt
Đã sẵn sàng. Trong app Rác Nổi: Tùy chỉnh → Nơi chạy AI → Thiết bị biên, nhập:
    192.168.1.23:8765
```

## Kết nối từ app

1. Mở app Rác Nổi → kéo xuống **Tùy chỉnh** → **Nơi chạy AI** → chọn **Thiết bị biên**.
2. Nhập địa chỉ Pi vừa in ra (ví dụ `192.168.1.23:8765`) → bấm **Kết nối**.
3. Dòng trạng thái hiện *Đã kết nối: Raspberry Pi …*. Từ đây ảnh, video và **camera trực tiếp** đều do Pi xử lý.
   Nếu mất kết nối, app tự chuyển về chạy AI trên điện thoại.

Kiểm tra nhanh: mở `http://<địa chỉ Pi>:8765` bằng trình duyệt trên điện thoại, thấy trang *Thiết bị biên Rác Nổi đang chạy* là được.

## Tự chạy khi Pi khởi động (không bắt buộc)

```bash
sudo cp ~/racnoi/edge/racnoi-edge.service /etc/systemd/system/
sudo sed -i "s#/home/pi#$HOME#g; s#User=pi#User=$USER#" /etc/systemd/system/racnoi-edge.service
sudo systemctl daemon-reload
sudo systemctl enable --now racnoi-edge
journalctl -u racnoi-edge -f      # xem nhật ký, địa chỉ và tốc độ
```

## Tốc độ nên kỳ vọng

Pi chỉ chạy bằng CPU. Theo số đo công bố của Ultralytics cho YOLO26s trên Raspberry Pi 5 ở ảnh 640: khoảng 350 ms/ảnh với ONNX.
Camera trực tiếp của app dùng ảnh 480 nên trên Pi 5 vào khoảng 4–5 lượt nhận dạng mỗi giây; Pi 4 chậm hơn khoảng 2–3 lần.
Số thật do chương trình tự đo và in ra khi khởi động.

## Gỡ lỗi

| Hiện tượng | Cách xử lý |
| --- | --- |
| App báo *Không kết nối được* | Kiểm tra Pi và điện thoại cùng Wi-Fi; chương trình đang chạy; gõ đúng địa chỉ và cổng `8765`. |
| Trang web báo bị chặn kết nối http | Dùng app APK (trình duyệt chặn trang https gọi địa chỉ http). |
| `pip install` báo không có onnxruntime | Hệ điều hành đang là 32-bit: cài lại Raspberry Pi OS **64-bit**. |
| Cổng 8765 đã có chương trình khác | Chạy `python racnoi_edge.py --port 8800` rồi nhập `địa_chỉ:8800` trong app. |
