#!/bin/bash
# BTC chạy: docker run --gpus '"device=0"' -v <dữ liệu>:/data:ro -v <kết quả>:/result <image> /bin/bash /code/predict.sh
# Đọc /data (chứa thư mục split, vd. /data/private_test/), ghi /result/submission.jsonl (tự tạo /result nếu chưa có),
# in thời gian nạp mô hình và thời gian dự đoán ra stdout. Tham số mặc định nằm trong scripts/predict.py.
cd /code || exit 1
exec python scripts/predict.py --data /data --out /result/submission.jsonl "$@"
