#!/bin/bash
# Theo hướng dẫn Docker của BTC: JupyterLab ở cổng 9777, mật khẩu zac2026; BTC mở predict_notebook.ipynb và chạy mọi ô.
cd /code || exit 1
exec jupyter lab --port 9777 --ip 0.0.0.0 --NotebookApp.password='zac2026' --NotebookApp.token='zac2026' --allow-root --no-browser
