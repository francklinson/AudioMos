#!/bin/bash
# LFM 音频模型 llama-server 启停（LFM3-Audio-2B / LFM2.5-Audio-1.5B）
# 用法: ./scripts/serve_lfm.sh {lfm3|lfm25} {start|stop|status} [GPU_ID]
set -e
MODEL_NAME=$1; CMD=$2; GPU=${3:-3}
BASE=/mnt/test/scripts/VersTTS
BIN=$BASE/llama-cpp-test/llama-b12531/llama-server
case $MODEL_NAME in
  lfm3)  MODEL=$BASE/lfm-models/LFM3-Audio-2B-Q8_0.gguf
         MMPROJ=$BASE/lfm-models/mmproj-LFM3-Audio-2B-Q8_0.gguf; PORT=8394 ;;
  lfm25) MODEL=$BASE/lfm-models/LFM2.5-Audio-1.5B-Q8_0.gguf
         MMPROJ=$BASE/lfm-models/mmproj-LFM2.5-Audio-1.5B-Q8_0.gguf
         TOK=$BASE/lfm-models/tokenizer-LFM2.5-Audio-1.5B-Q8_0.gguf; PORT=8395 ;;
  *) echo "用法: $0 {lfm3|lfm25} {start|stop|status} [GPU]"; exit 1 ;;
esac
PID_FILE=/tmp/lfm_${MODEL_NAME}.pid
LOG=/tmp/lfm_${MODEL_NAME}.log
case $CMD in
  start)
    [ -f "$PID_FILE" ] && kill -0 "$(cat $PID_FILE)" 2>/dev/null && { echo "已在运行"; exit 0; }
    EXTRA=""
    # LFM2.5 的 tokenizer-*.gguf 仅在官方说明要求时使用；llama-server 先尝试不带
    setsid env CUDA_VISIBLE_DEVICES=$GPU nohup "$BIN" \
      --model "$MODEL" --mmproj "$MMPROJ" $EXTRA \
      --port $PORT --host 127.0.0.1 \
      --n-gpu-layers 99 --ctx-size 8192 --no-warmup \
      > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PID_FILE"
    for i in $(seq 1 60); do
      sleep 3
      curl -sS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { echo "就绪: :$PORT (GPU$GPU)"; exit 0; }
      kill -0 "$(cat $PID_FILE)" 2>/dev/null || { echo "启动失败:"; tail -15 "$LOG"; exit 1; }
    done
    echo "超时，查看 $LOG"; exit 1 ;;
  stop)
    [ -f "$PID_FILE" ] && { kill -- -"$(cat $PID_FILE)" 2>/dev/null; sleep 3; kill -9 -- -"$(cat $PID_FILE)" 2>/dev/null; rm -f "$PID_FILE"; echo "已停止"; } || echo "未运行" ;;
  status)
    [ -f "$PID_FILE" ] && kill -0 "$(cat $PID_FILE)" 2>/dev/null && echo "运行中 (:$PORT)" || echo "未运行" ;;
esac
