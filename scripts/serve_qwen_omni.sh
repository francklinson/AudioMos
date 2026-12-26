#!/bin/bash
# Qwen2.5-Omni-7B llama-server 启停脚本（M0 探针用）
#
# 用法：
#   ./scripts/serve_qwen_omni.sh start [GPU_ID]   # 默认 GPU 6（避开 8391 的 GPU5 和主服务的 0/1/3）
#   ./scripts/serve_qwen_omni.sh stop
#   ./scripts/serve_qwen_omni.sh status
#
# 端口 8392（避开 8390/8391）。setsid 进程组隔离，防连带杀死（audio_city 的教训）。

PORT=8392
GPU=${2:-6}
BASE=/mnt/test/scripts/VersTTS
BIN=$BASE/llama-cpp-test/llama-b12531/llama-server
MODEL=${QWEN_MODEL:-$BASE/qwen-omni-models/Qwen2.5-Omni-7B-Q4_K_M.gguf}
MMPROJ=$BASE/qwen-omni-models/mmproj-Qwen2.5-Omni-7B-Q8_0.gguf
PID_FILE=/tmp/qwen_omni_llama.pid
LOG=/tmp/qwen_omni_llama.log

case "$1" in
  start)
    if [ -f "$PID_FILE" ] && kill -0 "$(cat $PID_FILE)" 2>/dev/null; then
        echo "已在运行 (PID $(cat $PID_FILE))"; exit 0
    fi
    for f in "$MODEL" "$MMPROJ"; do
        if [ ! -f "$f" ] || [ -f "$f.aria2" ]; then
            echo "权重未就绪: $f"; exit 1
        fi
    done
    setsid env CUDA_VISIBLE_DEVICES=$GPU nohup "$BIN" \
        --model "$MODEL" \
        --mmproj "$MMPROJ" \
        --port $PORT --host 127.0.0.1 \
        --n-gpu-layers 99 \
        --ctx-size 8192 \
        --no-warmup \
        > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PID_FILE"
    # 等 health
    for i in $(seq 1 60); do
        sleep 2
        if curl -sS --max-time 2 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q ok; then
            echo "就绪: http://127.0.0.1:$PORT (PID $(cat $PID_FILE), GPU $GPU)"; exit 0
        fi
        if ! kill -0 "$(cat $PID_FILE)" 2>/dev/null; then
            echo "启动失败，日志尾部:"; tail -20 "$LOG"; exit 1
        fi
    done
    echo "60s 未就绪，查看 $LOG"; exit 1
    ;;
  stop)
    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE")
        # 杀整个进程组（setsid 的意义）
        kill -- -"$PID" 2>/dev/null || kill "$PID" 2>/dev/null
        sleep 3
        kill -9 -- -"$PID" 2>/dev/null
        rm -f "$PID_FILE"
        echo "已停止"
    else
        echo "未在运行"
    fi
    ;;
  status)
    if [ -f "$PID_FILE" ] && kill -0 "$(cat $PID_FILE)" 2>/dev/null; then
        curl -sS --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | head -c 200
        echo
    else
        echo "未运行"
    fi
    ;;
  *)
    echo "用法: $0 {start|stop|status} [GPU_ID]"; exit 1
    ;;
esac
