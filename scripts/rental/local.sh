#!/bin/bash
# Chạy TRÊN MÁY CỦA TRÍ (WSL). Điều khiển buổi thuê GPU qua SSH.
#   bash scripts/rental/local.sh <user@host> <cổng ssh> send      # chép dữ liệu thi (train, public_test) và remote_run.sh lên máy thuê
#   bash scripts/rental/local.sh <user@host> <cổng ssh> start [bước...]   # chạy remote_run.sh ở nền trên máy thuê
#   PRIVATE=<thư mục private_test> bash scripts/rental/local.sh <user@host> <cổng ssh> send-private   # từ 20/11: chép private test
#   bash scripts/rental/local.sh <user@host> <cổng ssh> start setup image private private-check     # chạy private test một lần rồi kiểm file
#   bash scripts/rental/local.sh <user@host> <cổng ssh> status    # xem tiến độ
#   bash scripts/rental/local.sh <user@host> <cổng ssh> fetch     # tải log và kết quả về outputs/rental/<host>/
# Image lấy từ link Drive của file đã qua Test Solution (FILE_ID, MD5 bên dưới), nên buổi thuê thử đúng file sẽ nộp.
set -eu
DEST=${1:?user@host}; PORT=${2:?cổng ssh}; CMD=${3:?send|start|status|fetch}; shift 3
FILE_ID=${FILE_ID:-1zfVoMle_Beg7y-UOMwEpsBEb4lgYvE3i}
MD5=${MD5:-e08ba857257dd63d8500cfb34f11b2dc}
KEY=${KEY:-$HOME/.ssh/lifemate_rental}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DATA=${DATA:-$REPO/../data/lifemate/train+public_test}
PRIVATE=${PRIVATE:-$REPO/../data/lifemate/private_test}
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=accept-new"
case $CMD in
send)
  $SSH $DEST "mkdir -p lifemate/data"
  rsync -az --info=progress2 -e "$SSH" "$DATA/train" "$DATA/public_test" $DEST:lifemate/data/
  rsync -az -e "$SSH" "$REPO/scripts/rental/remote_run.sh" $DEST:lifemate/ ;;
send-private)
  [ -f "$PRIVATE/private_test.jsonl" ] || { echo "không thấy $PRIVATE/private_test.jsonl; đặt PRIVATE=<thư mục private_test đã giải nén>"; exit 1; }
  $SSH $DEST "mkdir -p lifemate/data"
  rsync -az --info=progress2 -e "$SSH" "${PRIVATE%/}/" $DEST:lifemate/data/private_test/  # đích cố định, tên thư mục giải nén không quan trọng
  rsync -az -e "$SSH" "$REPO/scripts/rental/remote_run.sh" $DEST:lifemate/ ;;
start)
  $SSH $DEST "cd lifemate && nohup bash remote_run.sh $FILE_ID $MD5 $* > run.log 2>&1 & echo đã chạy nền" ;;
status)
  $SSH $DEST "tail -15 lifemate/logs/steps.log 2>/dev/null; echo ---; tail -3 lifemate/run.log; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader" ;;
fetch)
  OUT=$REPO/outputs/rental/$(echo $DEST | sed 's/.*@//'); mkdir -p $OUT
  rsync -az -e "$SSH" --exclude image.tar.gz --exclude data $DEST:lifemate/ $OUT/ && echo "đã tải về $OUT" ;;
*) echo "lệnh không rõ: $CMD"; exit 1 ;;
esac
