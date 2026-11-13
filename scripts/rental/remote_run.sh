#!/bin/bash
# Chạy TRÊN MÁY THUÊ (máy ảo Ubuntu có GPU và chạy được Docker, vd. Vast.ai loại VM). Thử đúng file image đã nộp Test Solution.
#   bash remote_run.sh <id file Drive> <md5> [bước...]
# Bước mặc định: setup image val1 score val2 notebook public many asr summary. Mỗi bước ghi log riêng trong ~/lifemate/logs,
# bước lỗi không dừng các bước sau. Dữ liệu (train/, public_test/) do scripts/rental/local.sh chép lên ~/lifemate/data.
# Xong buổi thuê: xóa máy (dữ liệu thi không để lại, luật 8).
set -u
FILE_ID=${1:?id file Drive}; MD5=${2:?md5}; shift 2
STEPS=${*:-setup image val1 score val2 notebook public many asr summary}
W=$HOME/lifemate; IMG=${IMG:-lifemate:v3}; TAR=$W/image.tar.gz
VAL=/code/analysis/splits/val_ids.txt
mkdir -p $W/result $W/logs; chmod 777 $W/result
SUDO=""; [ "$(id -u)" != 0 ] && SUDO=sudo
run() {  # run <split> <lệnh trong container...>: như BTC chạy, không mạng, một GPU, /data chỉ đọc
  local split=$1; shift
  $SUDO docker run --rm --network none --gpus '"device=0"' -v $W/data/$split:/data/$split:ro -v $W/result:/result "$@"
}
say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a $W/logs/steps.log; }

for step in $STEPS; do
  say "bắt đầu: $step"
  case $step in
  setup)
    { nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; nproc; free -g | sed -n 2p; df -h $HOME | tail -1
      command -v docker >/dev/null || { $SUDO apt-get update -q && $SUDO apt-get install -y -q docker.io; }
      if ! $SUDO docker run --rm --gpus all ubuntu:22.04 nvidia-smi -L; then
        curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | $SUDO gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
        curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
          | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
          | $SUDO tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
        $SUDO apt-get update -q && $SUDO apt-get install -y -q nvidia-container-toolkit
        $SUDO nvidia-ctk runtime configure --runtime=docker && $SUDO systemctl restart docker
        $SUDO docker run --rm --gpus all ubuntu:22.04 nvidia-smi -L
      fi; } > $W/logs/setup.log 2>&1; say "setup exit $? | $(head -1 $W/logs/setup.log)" ;;
  image)
    { python3 -m pip --version >/dev/null 2>&1 || $SUDO apt-get install -y -q python3-pip
      python3 -m pip install -q --user gdown 2>/dev/null || python3 -m pip install -q --user --break-system-packages gdown
      [ -f $TAR ] || python3 -m gdown "$FILE_ID" -O $TAR
      got=$(md5sum $TAR | cut -d' ' -f1); echo "md5 $got (cần $MD5)"
      [ "$got" = "$MD5" ] || { echo "MD5 LỆCH"; exit 1; }
      $SUDO docker load -i $TAR && $SUDO docker images $IMG; } > $W/logs/image.log 2>&1; say "image exit $? | $(grep md5 $W/logs/image.log)" ;;
  val1|val2)
    run train $IMG /bin/bash /code/predict.sh --ids $VAL --out /result/$step.jsonl > $W/logs/$step.log 2>&1
    say "$step exit $? | $(grep 'dòng ->' $W/logs/$step.log | tail -1)" ;;
  score)
    run train $IMG python analysis/scorer.py --root /data --submission /result/val1.jsonl --ids analysis/splits/val_ids.txt \
      --report /result/val1_report.jsonl > $W/logs/score.log 2>&1; say "score exit $? | $(tail -3 $W/logs/score.log | tr '\n' ' ')" ;;
  notebook)
    run train -e LIFEMATE_IDS=$VAL $IMG jupyter nbconvert --to notebook --execute /code/predict_notebook.ipynb --output-dir /tmp \
      --ExecutePreprocessor.timeout=-1 > $W/logs/notebook.log 2>&1; say "notebook exit $?" ;;
  public)
    run public_test $IMG /bin/bash /code/predict.sh --out /result/public.jsonl > $W/logs/public.log 2>&1
    say "public exit $? | $(grep 'dòng ->' $W/logs/public.log | tail -1)" ;;
  many)
    mkdir -p $W/result/many; chmod 777 $W/result/many
    run train $IMG python analysis/run_many_apps.py --data /data/train --out /result/many/submission.jsonl > $W/logs/many.log 2>&1
    run train $IMG python analysis/run_many_apps.py --table /result/many --root /data > $W/logs/many_table.md 2>&1
    say "many exit $?" ;;
  asr)
    run train $IMG python analysis/test_asr_edge.py --data /data/train --out /result/asr_edge.json > $W/logs/asr.log 2>&1
    say "asr exit $? | $(tail -1 $W/logs/asr.log)" ;;
  summary)
    python3 - $W > $W/logs/summary.txt 2>&1 <<'PY'
import json, sys, os
W = sys.argv[1]
def load(name):
    p = f"{W}/result/{name}"
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else None
def times(name):
    rows = load(name)
    if not rows: return print(f"{name}: không có")
    t = sorted(r.get("time", 0) for r in rows)
    print(f"{name}: {len(rows)} dòng | TB {sum(t)/len(t)/1000:.2f} s | p95 {t[int(.95*len(t))]/1000:.2f} s | chậm nhất {t[-1]/1000:.2f} s | "
          f"> 25 s: {sum(x > 25000 for x in t)} | > 30 s: {sum(x > 30000 for x in t)} | không lời gọi: {sum(not r['tool_calls'] for r in rows)}")
def same(a, b):
    x, y = load(a), load(b)
    if not x or not y: return print(f"{a} so với {b}: thiếu file")
    key = lambda r: (r["id"], json.dumps(r["tool_calls"], sort_keys=True, ensure_ascii=False), r["state_hash"])
    diff = [p["id"] for p, q in zip(x, y) if key(p) != key(q)]
    print(f"{a} so với {b}: {len(x) - len(diff)}/{len(x)} mẫu giống hệt (tool_calls và state_hash); khác: {diff[:15]}")
for n in ("val1.jsonl", "val2.jsonl", "jupyter_submission.jsonl", "public.jsonl"): times(n)
same("val1.jsonl", "val2.jsonl"); same("val1.jsonl", "jupyter_submission.jsonl")
PY
    cat $W/logs/summary.txt; for f in setup score many_table.md asr; do echo "--- $f"; tail -12 $W/logs/$f* 2>/dev/null; done
    grep -h "tốc độ đo trong warmup\|^load model" $W/logs/val1.log | head -3 ;;
  *) say "không biết bước $step" ;;
  esac
done
say "XONG: $STEPS"
