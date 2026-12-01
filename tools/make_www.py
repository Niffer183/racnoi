"""Bọc phần thân trang (page_body.html, bản dùng chung với artifact trong Claude) thành www/index.html đầy đủ."""
import pathlib
root = pathlib.Path(__file__).resolve().parent.parent
body = (root / "tools" / "page_body.html").read_text(encoding="utf-8")
head = ('<!doctype html><html lang="vi"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'
        '<link rel="manifest" href="manifest.webmanifest"><link rel="icon" href="icon-192.png">'
        '<link rel="apple-touch-icon" href="icon-192.png"><meta name="mobile-web-app-capable" content="yes">'
        '<meta name="apple-mobile-web-app-capable" content="yes"><style>body{margin:0}img{max-width:100%}</style></head><body>')
(root / "www" / "index.html").write_text(head + body + "</body></html>", encoding="utf-8")
print("www/index.html written")
