#!/bin/bash
# Qwen2.5-Omni-3B vLLM 服务启停（Thinker-only，省显存）
#
# 用法：
#   ./scripts/serve_qwen_vllm.sh start [GPU_ID]   # 默认 GPU 5
#   ./scripts/serve_qwen_vllm.sh stop
#   ./scripts/serve_qwen_vllm.sh status
#
# 端口 8393。Thinker-only（enable_talker=False）约 17GB，4090 24G 可跑。

PORT=8397
GPU=${2:-5}
BASE=/mnt/test/scripts/VersTTS
MODEL=$BASE/qwen25-omni-3b
PID_FILE=/tmp/qwen25_3b_vllm.pid
LOG=/tmp/qwen25_3b_vllm.log

case "$1" in
  start)
    if [ -f "$PID_FILE" ] && kill -0 "$(cat $PID_FILE)" 2>/dev/null; then
        echo "已在运行 (PID $(cat $PID_FILE))"; exit 0
    fi
    if [ ! -f "$MODEL/config.json" ]; then
        echo "权重未就绪: $MODEL"; exit 1
    fi
    setsid env CUDA_VISIBLE_DEVICES=$GPU FLASHINFER_WORKSPACE_BASE=/tmp/flashinfer_home VLLM_CACHE_ROOT=/tmp/vllm_cache XDG_CONFIG_HOME=/tmp/xdg_config nohup python3 -m vllm.entrypoints.openai.api_server \
        --model "$MODEL" \
        --served-model-name Qwen2.5-Omni-3B \
        --port $PORT --host 127.0.0.1 \
        --gpu-memory-utilization 0.90 \
        --max-model-len 8192 \
        --hf-overrides '{"enable_talker": false, "enable_audio_output": false}' \
        --limit-mm-per-prompt '{"audio": 1}' \
        > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PID_FILE"
    for i in $(seq 1 90); do
        sleep 5
        if curl -sS --max-time 2 "http://127.0.0.1:$PORT/health" 2>/dev/null >/dev/null; then
            echo "就绪: http://127.0.0.1:$PORT (PID $(cat $PID_FILE), GPU $GPU, Thinker-only)"; exit 0
        fi
        if ! kill -0 "$(cat $PID_FILE)" 2>/dev/null; then
            echo "启动失败，日志尾部:"; tail -20 "$LOG"; exit 1
        fi
    done
    echo "450s 未就绪，查看 $LOG"; exit 1
    ;;
  stop)
    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE")
        kill -- -"$PID" 2>/dev/null || kill "$PID" 2>/dev/null
        sleep 5
        kill -9 -- -"$PID" 2>/dev/null
        rm -f "$PID_FILE"
        echo "已停止"
    else
        echo "未在运行"
    fi
    ;;
  status)
    if [ -f "$PID_FILE" ] && kill -0 "$(cat $PID_FILE)" 2>/dev/null; then
        curl -sS --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null && echo " (healthy)" || echo "(启动中)"
    else
        echo "未运行"
    fi
    ;;
  *)
    echo "用法: $0 {start|stop|status} [GPU_ID]"; exit 1
    ;;
esac
