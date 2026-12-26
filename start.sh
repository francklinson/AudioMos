#!/bin/bash
# AudioMOS 服务管理脚本
# 2026-05-12
# 获取脚本所在目录的绝对路径
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$SCRIPT_DIR"
# 读取配置文件中的端口
CONFIG_FILE="$SCRIPT_DIR/config/config.yaml"
# 加载敏感配置（JWT 签名密钥等）。.env.secret 已被 .gitignore 忽略；
# config.yaml 中 secret_key 保持哨兵值，真实密钥只经此文件注入（2026-11-21 安全评审修复）。
if [ -z "$AUDIOMOS_SECRET_KEY" ] && [ -f "$SCRIPT_DIR/.env.secret" ]; then
    # shellcheck disable=SC1091
    . "$SCRIPT_DIR/.env.secret"
fi
# 从 YAML 文件读取端口的函数
read_yaml_value() {
    local file="$1"
    local key="$2"
    local default="$3"
    if [ -f "$file" ]; then
        # 使用 grep 和 sed 提取 YAML 值
        local value=$(grep -E "^\s*$key:" "$file" | head -1 | sed 's/.*:\s*//' | sed 's/"//g' | tr -d ' ')
        if [ -n "$value" ]; then
            echo "$value"
            return
        fi
    fi
    echo "$default"
}
# 读取嵌套 YAML 值 (如 server.backend.port)
read_nested_yaml() {
    local file="$1"
    local section="$2"
    local subsection="$3"
    local key="$4"
    local default="$5"
    if [ -f "$file" ]; then
        # 找到 section 下的 subsection 下的 key
        local in_section=false
        local in_subsection=false
        
        while IFS= read -r line; do
            # 检查是否进入目标 section
            if echo "$line" | grep -qE "^$section:"; then
                in_section=true
                continue
            fi
            
            # 如果在 section 中，检查是否进入 subsection
            if $in_section && echo "$line" | grep -qE "^\s+$subsection:"; then
                in_subsection=true
                continue
            fi
            
            # 如果在 subsection 中，查找 key
            if $in_subsection && echo "$line" | grep -qE "^\s+$key:"; then
                local value=$(echo "$line" | sed 's/.*:\s*//' | sed 's/"//g' | tr -d ' ')
                if [ -n "$value" ]; then
                    echo "$value"
                    return
                fi
            fi
            
            # 如果缩进减少，退出 subsection
            if $in_subsection && echo "$line" | grep -qE "^\S"; then
                in_subsection=false
            fi
            
            # 如果缩进减少，退出 section
            if $in_section && echo "$line" | grep -qE "^\S" && ! echo "$line" | grep -qE "^$section:"; then
                in_section=false
            fi
        done < "$file"
    fi
    
    echo "$default"
}

# 检测 host 是否支持的函数
check_host_support() {
    local host="$1"
    local port="${2:-8000}"
    
    # 使用 Python 检测，并捕获退出码
    python3 << EOF
import socket
import sys
try:
    socket.getaddrinfo('$host', $port, socket.AF_INET, socket.SOCK_STREAM)
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(('$host', 0))
    s.close()
    sys.exit(0)
except Exception as e:
    sys.exit(1)
EOF
    local exit_code=$?
    return $exit_code
}

# 获取最佳 host
get_best_host() {
    # 优先尝试 127.0.0.1，如果不支持则尝试 0.0.0.0
    if check_host_support "127.0.0.1"; then
        echo "127.0.0.1"
    elif check_host_support "0.0.0.0"; then
        echo "0.0.0.0"
    else
        echo "127.0.0.1"  # 默认返回最安全的
    fi
}

# 获取服务器IP的函数
get_server_ip() {
    # 方法1: 通过UDP连接外部地址获取
    local ip=$(python3 -c "
import socket
import sys
try:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(2)
    s.connect(('8.8.8.8', 80))
    ip = s.getsockname()[0]
    s.close()
    print(ip)
    sys.exit(0)
except:
    sys.exit(1)
" 2>/dev/null)
    
    if [ -n "$ip" ]; then
        echo "$ip"
        return
    fi
    
    # 方法2: 通过hostname获取
    local hostname=$(hostname)
    ip=$(python3 -c "
import socket
import sys
try:
    ip = socket.gethostbyname('$hostname')
    if ip and ip != '127.0.0.1':
        print(ip)
        sys.exit(0)
except:
    pass
sys.exit(1)
" 2>/dev/null)
    
    echo "$ip"
}

# 获取适合服务器的最佳host
get_best_host_for_server() {
    # 优先尝试 0.0.0.0
    if check_host_support "0.0.0.0"; then
        echo "0.0.0.0"
        return
    fi
    
    # 尝试获取服务器实际IP
    local server_ip=$(get_server_ip)
    if [ -n "$server_ip" ] && check_host_support "$server_ip"; then
        echo "$server_ip"
        return
    fi
    
    # 最后使用 127.0.0.1
    echo "127.0.0.1"
}

# 验证并修复 host 配置
validate_host() {
    local host="$1"
    local service_name="$2"
    
    # 如果配置的是 "auto"，自动选择最佳host
    if [ "$host" = "auto" ] || [ "$host" = "AUTO" ] || [ "$host" = "Auto" ]; then
        local new_host=$(get_best_host_for_server)
        if [ "$new_host" = "0.0.0.0" ]; then
            echo "ℹ️  $service_name 使用 auto 模式，自动选择 host: $new_host (支持外部访问)" >&2
        elif [ "$new_host" != "127.0.0.1" ] && [ "$new_host" != "localhost" ]; then
            echo "ℹ️  $service_name 使用 auto 模式，自动选择 host: $new_host (服务器实际IP)" >&2
        else
            echo "⚠️  $service_name 使用 auto 模式，但无法获取公网IP，使用: $new_host (仅本地访问)" >&2
        fi
        echo "$new_host"
        return
    fi
    
    # 如果配置的是 0.0.0.0，检查是否支持
    if [ "$host" = "0.0.0.0" ]; then
        if ! check_host_support "0.0.0.0"; then
            # 尝试获取服务器实际IP
            local server_ip=$(get_server_ip)
            if [ -n "$server_ip" ] && check_host_support "$server_ip"; then
                echo "⚠️  当前系统不支持 0.0.0.0，已将 $service_name 的 host 自动调整为服务器实际IP: $server_ip" >&2
                echo "   如需使用 0.0.0.0，请检查 /etc/hosts 或系统网络配置" >&2
                echo "$server_ip"
                return
            else
                local new_host="127.0.0.1"
                echo "⚠️  当前系统不支持 0.0.0.0，且无法获取服务器IP，已将 $service_name 的 host 自动调整为 $new_host" >&2
                echo "   注意: 此配置仅允许本机访问！" >&2
                echo "$new_host"
                return
            fi
        else
            # 支持 0.0.0.0，直接使用
            echo "$host"
            return
        fi
    fi
    
    # 检查配置的 host 是否支持
    if ! check_host_support "$host"; then
        local new_host=$(get_best_host_for_server)
        echo "⚠️  配置的 host '$host' 在当前系统不可用，已将 $service_name 的 host 自动调整为 $new_host" >&2
        echo "$new_host"
        return
    fi
    
    # 配置正常，直接使用
    echo "$host"
}

# 读取配置（优先使用环境变量，其次配置文件，最后默认值）
BACKEND_HOST="${AUDIOMOS_HOST:-$(read_yaml_value "$CONFIG_FILE" "host" "0.0.0.0")}"
BACKEND_PORT="${AUDIOMOS_PORT:-$(read_yaml_value "$CONFIG_FILE" "port" "8002")}"

echo ""
echo "================================"
echo "  服务配置"
echo "================================"
echo ""
echo "  服务地址: $BACKEND_HOST:$BACKEND_PORT"
echo ""

# 如果配置的是 auto，进行自动检测
if [ "$BACKEND_HOST" = "auto" ]; then
    BACKEND_HOST=$(validate_host "$BACKEND_HOST" "AudioMOS")
fi

echo ""

# PID 文件路径
BACKEND_PID_FILE="$SCRIPT_DIR/.backend.pid"

# AI 听诊依赖：audio.cpp 推理服务（端口 8391，ming3_diag 听审模型）
AUDIOCPP_DIR="/mnt/test/scripts/VersTTS/audiocpp-test"
AUDIOCPP_PID_FILE="$SCRIPT_DIR/.audiocpp.pid"

# 启动 audio.cpp 服务（已在运行则跳过；失败不阻塞主服务——听诊功能不可用但评分正常）
# 2026-12-05 自适应选卡：audiocpp 的 device 是启动时静态写死的（不支持运行时自动选卡），
# 此前固定 device 3 被其他进程挤占后 ming3_diag 加载即 503。现启动前用 nvidia-smi 选
# 当前空闲显存最大的卡，渲染生成 server_audiocity.runtime.json 再启动；静态
# server_audiocity.json 保留为模板（其 device 字段会被运行时覆盖）。
start_audiocpp() {
    if curl -s --max-time 2 http://127.0.0.1:8391/health > /dev/null 2>&1; then
        echo "✅ AI 听诊服务已在运行 (:8391)"
        return 0
    fi
    if [ ! -x "$AUDIOCPP_DIR/audiocpp_server" ]; then
        echo "⚠️  audio.cpp 服务未找到: $AUDIOCPP_DIR/audiocpp_server"
        echo "   AI 听诊功能将不可用（评分功能不受影响）"
        return 0
    fi
    # ── 选最闲卡：空闲显存最大的 GPU（无 nvidia-smi/无 GPU 时回退 device 0）──
    local AUDIOCPP_DEVICE=0
    if command -v nvidia-smi > /dev/null 2>&1; then
        local best_free=0
        while IFS=',' read -r idx free_mb; do
            free_mb=$((free_mb))
            if [ "$free_mb" -gt "$best_free" ]; then
                best_free=$free_mb
                AUDIOCPP_DEVICE=$idx
            fi
        done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
        echo "AI 听诊选卡: GPU $AUDIOCPP_DEVICE (空闲 ${best_free}MiB)"
    fi
    # ── 渲染运行时配置：顶层 device 与听检引擎的 per-model device 统一覆盖 ──
    local RUNTIME_CFG="$AUDIOCPP_DIR/server_audiocity.runtime.json"
    if command -v python3 > /dev/null 2>&1; then
        if ! python3 - "$AUDIOCPP_DIR/server_audiocity.json" "$RUNTIME_CFG" "$AUDIOCPP_DEVICE" << 'PYEOF'
import json, sys
src, dst, device = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(src) as f:
    cfg = json.load(f)
cfg["device"] = device
# 听检引擎（ming3_diag/jev_probe）显式钉卡（模板里带 device 字段），
# 与顶层 device 保持一致，避免顶层换卡后引擎还留在旧卡上。
for m in cfg.get("models", []):
    if m.get("id") in ("ming3_diag", "jev_probe"):
        m["device"] = device
with open(dst, "w") as f:
    json.dump(cfg, f, ensure_ascii=False, indent=2)
PYEOF
        then
            echo "⚠️  运行时配置渲染失败，回退使用静态 server_audiocity.json"
            RUNTIME_CFG="server_audiocity.json"
        fi
    else
        echo "⚠️  python3 不可用，回退使用静态 server_audiocity.json"
        RUNTIME_CFG="server_audiocity.json"
    fi
    echo "启动 AI 听诊服务 (audio.cpp :8391, 配置: $RUNTIME_CFG)..."
    pushd "$AUDIOCPP_DIR" > /dev/null
    setsid nohup ./audiocpp_server --config "$RUNTIME_CFG" \
        > /tmp/audiocpp_8391.log 2>&1 < /dev/null &
    echo $! > "$AUDIOCPP_PID_FILE"
    popd > /dev/null
    local count=0
    while [ $count -lt 30 ]; do
        if curl -s --max-time 2 http://127.0.0.1:8391/health > /dev/null 2>&1; then
            echo "✅ AI 听诊服务就绪 (:8391)"
            return 0
        fi
        sleep 1
        count=$((count + 1))
    done
    echo "⚠️  AI 听诊服务启动超时（30s），听诊功能暂不可用"
    echo "   查看: tail -20 /tmp/audiocpp_8391.log"
    return 0
}

# 停止 audio.cpp 服务
stop_audiocpp() {
    if [ -f "$AUDIOCPP_PID_FILE" ]; then
        local pid=$(cat "$AUDIOCPP_PID_FILE")
        # 2026-11-21 评审修复：原来只判 PID 存在就 kill 进程组，机器重启后 PID 复用
        # 会误杀无关进程。现校验进程名确为 audiocpp_server（与下方端口兜底逻辑一致）。
        local pname=$(ps -p "$pid" -o comm= 2>/dev/null)
        if [ -n "$pname" ] && [ "$pname" = "audiocpp_server" ]; then
            echo "停止 AI 听诊服务 (PID: $pid)..."
            kill -- -"$pid" 2>/dev/null || kill "$pid" 2>/dev/null
            sleep 2
            kill -9 -- -"$pid" 2>/dev/null || true
        elif [ -n "$pname" ]; then
            echo "⚠️  .audiocpp.pid 中的 PID $pid 现为 $pname（非 audiocpp_server），跳过清理"
        fi
        rm -f "$AUDIOCPP_PID_FILE"
    fi
    # 端口兜底清理（仅 audiocpp_server 进程）
    local port_pid=$(lsof -ti :8391 -sTCP:LISTEN 2>/dev/null)
    if [ -n "$port_pid" ]; then
        for pid in $port_pid; do
            local pname=$(ps -p "$pid" -o comm= 2>/dev/null)
            if [ "$pname" = "audiocpp_server" ]; then
                echo "清理 8391 残留进程 (PID: $pid)"
                kill -9 "$pid" 2>/dev/null || true
            fi
        done
    fi
}

# 查询 audio.cpp 服务状态
audiocpp_status() {
    if curl -s --max-time 2 http://127.0.0.1:8391/health > /dev/null 2>&1; then
        echo "✅ AI 听诊服务: 运行中 (:8391)"
    else
        echo "❌ AI 听诊服务: 未运行（听诊功能不可用）"
    fi
}

# 显示帮助信息
show_help() {
    echo "================================"
    echo "  AudioMOS 服务管理脚本"
    echo "================================"
    echo ""
    echo "用法: ./start.sh [命令] [选项]"
    echo ""
    echo "命令:"
    echo "  start           启动服务（含 AI 听诊 audio.cpp :8391）"
    echo "  stop            停止所有服务"
    echo "  restart         重启服务"
    echo "  status          查看服务状态"
    echo "  models          检查模型文件状态"
    echo "  help            显示帮助信息"
    echo ""
    echo "选项:"
    echo "  --port <port>   指定端口"
    echo "  --host <host>   指定地址"
    echo ""
    echo ""
    echo "当前配置:"
    echo "  后端: $BACKEND_HOST:$BACKEND_PORT"
    echo ""
    echo "环境变量(部署时设置):"
    echo "  AUDIOMOS_HOST             服务主机地址"
    echo "  AUDIOMOS_PORT             服务端口"
    echo "  AUDIOMOS_SECRET_KEY       JWT密钥 (部署时必改)"
    echo "  AUDIOMOS_ADMIN_PASSWORD   管理员密码"
    echo "  AUDIOMOS_CORS_ORIGINS     CORS允许来源,逗号分隔"
    echo "  AUDIOMOS_REF_DIR          参考音频目录"
    echo "  AUDIOMOS_UPLOAD_DIR       上传目录"
    echo "  AUDIOMOS_RESULT_DIR       结果目录"
    echo "  AUDIOMOS_LOG_LEVEL        日志级别"
    echo "  AUDIOMOS_CUDA_ENABLED     CUDA启用(true/false)"
    echo "  CUDA_VISIBLE_DEVICES      GPU设备ID"
    echo ""
    echo "快速安全启动示例:"
    echo '  export AUDIOMOS_SECRET_KEY="$(openssl rand -hex 32)"'
    echo '  export AUDIOMOS_ADMIN_PASSWORD="YourP@ss123"'
    echo '  export AUDIOMOS_CORS_ORIGINS="https://your-domain.com"'
    echo "  bash start.sh start"
    echo ""
}

# 检查服务是否正在运行
check_status() {
    local backend_running=false
    local server_pid=""

    # 检查服务 PID（优先）
    if [ -f "$SCRIPT_DIR/.server.pid" ]; then
        server_pid=$(cat "$SCRIPT_DIR/.server.pid")
        if ps -p "$server_pid" > /dev/null 2>&1; then
            backend_running=true
        fi
    fi

    # 回退检查传统后端 PID
    if ! $backend_running && [ -f "$BACKEND_PID_FILE" ]; then
        local backend_pid=$(cat "$BACKEND_PID_FILE")
        if ps -p "$backend_pid" > /dev/null 2>&1; then
            backend_running=true
        fi
    fi

    if $backend_running; then
        echo "running"
    else
        echo "stopped"
    fi
}

# 显示服务状态
show_status() {
    echo "================================"
    echo "  AudioMOS 服务状态"
    echo "================================"
    echo ""

    local status=$(check_status)

    if [ "$status" = "running" ]; then
        local _pid="$(cat "$SCRIPT_DIR/.server.pid" 2>/dev/null || cat "$BACKEND_PID_FILE" 2>/dev/null || echo "?")"
        echo "✅ AudioMOS 服务: 运行中 (PID: $_pid)"
        echo "   地址: http://$BACKEND_HOST:$BACKEND_PORT"
        echo ""
        echo "📡 前端页面: http://$BACKEND_HOST:$BACKEND_PORT"
        echo "📚 API文档:  http://$BACKEND_HOST:$BACKEND_PORT/docs"
    elif [ "$status" = "backend_only" ]; then
        local _pid="$(cat "$BACKEND_PID_FILE" 2>/dev/null || echo "?")"
        echo "✅ 后端服务: 运行中 (PID: $_pid)"
        echo "   地址: http://$BACKEND_HOST:$BACKEND_PORT"
        echo ""
        echo "❌ 后端服务: 未运行"
        echo ""
    else
        echo "❌ 后端服务: 未运行"
    fi
    echo ""
}

# 检查模型文件
check_models() {
    echo "================================"
    echo "  检查模型文件"
    echo "================================"
    echo ""

    local all_ready=true

    # 1. 检查TCF模型 (音色还原度) - CAM++单模型
    echo "🔍 检查 TCF (音色还原度) 模型..."
    echo "   模型: CAM++ (轻量高效, 7.2M参数)"
    echo ""
    echo "   检查路径:"
    echo "      项目路径: $SCRIPT_DIR/models/tcf/"
    echo "      缓存路径: $HOME/.cache/modelscope/hub/"
    echo ""

    local tcf_available=0
    local model_name="campplus"
    local model_id="damo/speech_campplus_sv_zh-cn_16k-common"
    local project_path="$SCRIPT_DIR/models/tcf/$model_name/configuration.json"
    local cache_path="$HOME/.cache/modelscope/hub/$model_id/configuration.json"

    if [ -f "$project_path" ]; then
        echo "   ✅ $model_name"
        echo "      来源: 项目路径"
        echo "      位置: $SCRIPT_DIR/models/tcf/$model_name/"
        tcf_available=1
    elif [ -f "$cache_path" ]; then
        echo "   ✅ $model_name"
        echo "      来源: 本地缓存"
        echo "      位置: $HOME/.cache/modelscope/hub/$model_id/"
        tcf_available=1
    else
        echo "   ❌ $model_name"
        echo "      状态: 缺失"
        echo "      期望路径: $SCRIPT_DIR/models/tcf/$model_name/"
        echo "      模型ID: $model_id"
    fi

    echo ""
    echo "   汇总:"
    if [ $tcf_available -eq 0 ]; then
        echo "      ⚠️  TCF模型缺失，音色还原度评分将不可用"
        all_ready=false
    else
        echo "      ✅ TCF模型已就绪"
    fi
    echo ""

    # 2. 检查WeNet模型 (WER语音识别) - 优先检查项目路径
    echo "🔍 检查 WeNet (语音识别) 模型..."
    echo "   说明: 用于计算WER(词错误率)"
    echo ""
    echo "   检查路径:"
    echo "      项目路径: $SCRIPT_DIR/models/wenet/"
    echo "      缓存路径: $HOME/.wenet/wenetspeech/"
    echo ""

    local wenet_project_path="$SCRIPT_DIR/models/wenet/final.pt"
    local wenet_cache_path="$HOME/.wenet/wenetspeech/final.pt"

    if [ -f "$wenet_project_path" ]; then
        echo "   ✅ WeNet模型已就绪"
        echo "      来源: 项目路径"
        echo "      位置: $SCRIPT_DIR/models/wenet/"
        echo "      主文件: final.pt"
    elif [ -f "$wenet_cache_path" ]; then
        echo "   ✅ WeNet模型已就绪"
        echo "      来源: 本地缓存"
        echo "      位置: $HOME/.wenet/wenetspeech/"
        echo "      主文件: final.pt"
    else
        echo "   ❌ WeNet模型缺失"
        echo "      状态: 未找到"
        echo "      期望路径(项目): $SCRIPT_DIR/models/wenet/final.pt"
        echo "      期望路径(缓存): $HOME/.wenet/wenetspeech/final.pt"
        echo "      下载命令: wenet.load_model('wenetspeech') 会自动下载"
        all_ready=false
    fi
    echo ""

    # 3. 检查NISQA模型
    echo "🔍 检查 NISQA 模型..."
    echo "   说明: 语音质量评估模型"
    echo ""
    echo "   检查路径:"
    echo "      项目路径: $SCRIPT_DIR/models/nisqa/weights/"
    echo "      算法路径: $SCRIPT_DIR/app/algorithms/nisqa/weights/"
    echo ""

    local nisqa_model_path="$SCRIPT_DIR/models/nisqa/weights/nisqa.tar"
    local nisqa_model_path_old="$SCRIPT_DIR/app/algorithms/nisqa/weights/nisqa.tar"

    if [ -f "$nisqa_model_path" ]; then
        echo "   ✅ NISQA模型已就绪"
        echo "      来源: 项目路径"
        echo "      位置: $nisqa_model_path"
        local nisqa_size=$(du -sh "$nisqa_model_path" 2>/dev/null | cut -f1)
        echo "      大小: $nisqa_size"
    elif [ -f "$nisqa_model_path_old" ]; then
        echo "   ✅ NISQA模型已就绪"
        echo "      来源: 算法路径"
        echo "      位置: $nisqa_model_path_old"
        local nisqa_size=$(du -sh "$nisqa_model_path_old" 2>/dev/null | cut -f1)
        echo "      大小: $nisqa_size"
    else
        echo "   ⚠️  NISQA模型缺失 (可选依赖)"
        echo "      状态: 未找到"
        echo "      期望路径(项目): $nisqa_model_path"
        echo "      期望路径(算法): $nisqa_model_path_old"
        echo "      说明: NISQA是可选依赖，缺失时不影响核心功能"
    fi
    echo ""

    # 4. 检查DNSMOS模型
    echo "🔍 检查 DNSMOS 模型..."
    echo "   说明: DNSMOS语音质量评估 (P808 + Primary)"
    echo ""
    echo "   检查路径:"
    echo "      项目路径: $SCRIPT_DIR/models/dnsmos/"
    echo "      算法路径: $SCRIPT_DIR/app/algorithms/dnsmos/"
    echo ""

    local dnsmos_p808_path="$SCRIPT_DIR/models/dnsmos/DNSMOS/model_v8.onnx"
    local dnsmos_primary_path="$SCRIPT_DIR/models/dnsmos/pDNSMOS/sig_bak_ovr.onnx"
    local dnsmos_p808_path_old="$SCRIPT_DIR/app/algorithms/dnsmos/DNSMOS/model_v8.onnx"
    local dnsmos_primary_path_old="$SCRIPT_DIR/app/algorithms/dnsmos/pDNSMOS/sig_bak_ovr.onnx"
    local dnsmos_ok=true

    echo "   检查子模型:"

    # 检查P808模型
    if [ -f "$dnsmos_p808_path" ]; then
        echo "      ✅ P808模型"
        echo "         来源: 项目路径"
        echo "         位置: $dnsmos_p808_path"
        local p808_size=$(du -sh "$dnsmos_p808_path" 2>/dev/null | cut -f1)
        echo "         大小: $p808_size"
    elif [ -f "$dnsmos_p808_path_old" ]; then
        echo "      ✅ P808模型"
        echo "         来源: 算法路径"
        echo "         位置: $dnsmos_p808_path_old"
        local p808_size=$(du -sh "$dnsmos_p808_path_old" 2>/dev/null | cut -f1)
        echo "         大小: $p808_size"
    else
        echo "      ⚠️  P808模型缺失 (可选)"
        echo "         期望路径(项目): $dnsmos_p808_path"
        echo "         期望路径(算法): $dnsmos_p808_path_old"
        dnsmos_ok=false
    fi

    # 检查Primary模型
    if [ -f "$dnsmos_primary_path" ]; then
        echo "      ✅ Primary模型"
        echo "         来源: 项目路径"
        echo "         位置: $dnsmos_primary_path"
        local primary_size=$(du -sh "$dnsmos_primary_path" 2>/dev/null | cut -f1)
        echo "         大小: $primary_size"
    elif [ -f "$dnsmos_primary_path_old" ]; then
        echo "      ✅ Primary模型"
        echo "         来源: 算法路径"
        echo "         位置: $dnsmos_primary_path_old"
        local primary_size=$(du -sh "$dnsmos_primary_path_old" 2>/dev/null | cut -f1)
        echo "         大小: $primary_size"
    else
        echo "      ⚠️  Primary模型缺失 (可选)"
        echo "         期望路径(项目): $dnsmos_primary_path"
        echo "         期望路径(算法): $dnsmos_primary_path_old"
        dnsmos_ok=false
    fi

    echo ""
    echo "   汇总:"
    if $dnsmos_ok; then
        echo "      ✅ DNSMOS模型已就绪"
    else
        echo "      ⚠️  DNSMOS部分模型缺失 (可选依赖)"
        echo "      说明: DNSMOS是可选依赖，缺失时不影响核心功能"
    fi
    echo ""

    # 5. 检查DNSMOS-C / DNSMOSPro模型 (无参考MOS, 各3个checkpoint)
    echo "🔍 检查 DNSMOS-C / DNSMOSPro 模型..."
    echo "   说明: 无参考语音质量评估 (torch.jit脚本化模型, 各3个checkpoint)"
    echo ""
    echo "   检查路径:"
    echo "      DNSMOS-C:    $SCRIPT_DIR/models/DNSMOS-C/<子目录>/model_best.pt"
    echo "      DNSMOSPro:   $SCRIPT_DIR/models/DNSMOSPro/<子目录>/model_best.pt"
    echo ""

    # DNSMOS-C 子目录: NISQA / BVCC / Tencent
    local dnsmosc_subs="NISQA BVCC Tencent"
    # DNSMOSPro 子目录: NISQA / BVCC / VCC2018
    local dnsmospro_subs="NISQA BVCC VCC2018"
    local dnsmosc_pro_ok=true
    local missing_ckpts=()

    echo "   检查 DNSMOS-C checkpoints:"
    for sub in $dnsmosc_subs; do
        local ckpt="$SCRIPT_DIR/models/DNSMOS-C/$sub/model_best.pt"
        if [ -f "$ckpt" ]; then
            local ckpt_size=$(du -sh "$ckpt" 2>/dev/null | cut -f1)
            echo "      ✅ DNSMOS-C/$sub ($ckpt_size)"
        else
            echo "      ❌ DNSMOS-C/$sub 缺失"
            echo "         期望路径: $ckpt"
            dnsmosc_pro_ok=false
            missing_ckpts+=("DNSMOS-C/$sub")
        fi
    done

    echo "   检查 DNSMOSPro checkpoints:"
    for sub in $dnsmospro_subs; do
        local ckpt="$SCRIPT_DIR/models/DNSMOSPro/$sub/model_best.pt"
        if [ -f "$ckpt" ]; then
            local ckpt_size=$(du -sh "$ckpt" 2>/dev/null | cut -f1)
            echo "      ✅ DNSMOSPro/$sub ($ckpt_size)"
        else
            echo "      ❌ DNSMOSPro/$sub 缺失"
            echo "         期望路径: $ckpt"
            dnsmosc_pro_ok=false
            missing_ckpts+=("DNSMOSPro/$sub")
        fi
    done

    echo ""
    echo "   汇总:"
    if $dnsmosc_pro_ok; then
        echo "      ✅ DNSMOS-C / DNSMOSPro 模型已就绪 (6个checkpoint)"
    else
        echo "      ⚠️  DNSMOS-C / DNSMOSPro 部分checkpoint缺失 (可选依赖)"
        echo "      缺失: ${missing_ckpts[*]}"
        echo "      说明: 缺失的子指标将返回0分，不影响其它指标"
    fi
    echo ""

    # 6. 检查Scoreq模型 (通过Python检查)
    echo "🔍 检查 Scoreq 模块..."
    echo "   说明: 语音质量评估模块"
    echo ""
    if source .venv/bin/activate && python -c "import scoreq; print('OK')" 2>/dev/null | grep -q "OK"; then
        echo "   ✅ Scoreq模块已安装"
        local scoreq_path=$(source .venv/bin/activate && python -c "import scoreq; print(scoreq.__file__)" 2>/dev/null)
        echo "      来源: Python包"
        echo "      位置: $scoreq_path"
    else
        echo "   ⚠️  Scoreq模块未安装 (可选依赖)"
        echo "      状态: 未安装"
        echo "      说明: Scoreq是可选依赖，缺失时不影响核心功能"
    fi
    echo ""

    # 7. 检查speechmetrics (通过Python检查)
    echo "🔍 检查 SpeechMetrics 模块..."
    echo "   说明: 语音质量评估指标库 (STOI/SISDR等)"
    echo ""
    if source .venv/bin/activate && PYTHONPATH="$SCRIPT_DIR/app/algorithms:$PYTHONPATH" python -c "import speechmetrics; print('OK')" 2>/dev/null | grep -q "OK"; then
        echo "   ✅ SpeechMetrics模块已就绪"
        echo "      来源: 项目算法目录"
        echo "      位置: $SCRIPT_DIR/app/algorithms/speechmetrics/"
    else
        echo "   ⚠️  SpeechMetrics模块未就绪 (可选依赖)"
        echo "      状态: 未就绪"
        echo "      说明: SpeechMetrics是可选依赖，缺失时不影响核心功能"
    fi
    echo ""

    # 8. 检查UTMOS模型
    echo "🔍 检查 UTMOS 模型..."
    echo "   说明: UTokyo-SaruLab MOS预测系统 (VoiceMOS 2024第一名)"
    echo ""
    echo "   检查路径:"
    echo "      项目路径: $SCRIPT_DIR/models/utmos/models/fusion_stage3/"
    echo ""

    local utmos_model_dir="$SCRIPT_DIR/models/utmos/models/fusion_stage3"
    local utmos_ok=true

    if [ -d "$utmos_model_dir" ]; then
        # 只统计大于 0 的有效模型文件
        local utmos_count=$(find "$utmos_model_dir" -name "*.pth" -size +0 | wc -l)
        echo "   模型文件:"
        for f in "$utmos_model_dir"/fold*.pth; do
            if [ -f "$f" ]; then
                local fname=$(basename "$f")
                local fsize=$(du -sh "$f" 2>/dev/null | cut -f1)
                # 检查文件大小是否为 0
                if [ "$(stat -c%s "$f" 2>/dev/null)" -gt 0 ]; then
                    echo "      ✅ $fname ($fsize)"
                else
                    echo "      ❌ $fname (0 字节 - 无效文件)"
                fi
            fi
        done
        echo ""
        if [ $utmos_count -ge 5 ]; then
            echo "   ✅ UTMOSv2模型已就绪 ($utmos_count个fold)"
            echo "      来源: 项目路径"
            echo "      位置: $utmos_model_dir"
        else
            echo "   ⚠️  UTMOSv2模型不完整 ($utmos_count/5个fold)"
            echo "      位置: $utmos_model_dir"
            utmos_ok=false
        fi
    else
        echo "   ❌ UTMOSv2模型缺失"
        echo "      状态: 未找到"
        echo "      期望路径: $utmos_model_dir"
        echo "      下载命令: python download_utmos_models.py"
        utmos_ok=false
    fi

    echo ""
    # 检查UTMOS模块
    if source .venv/bin/activate && PYTHONPATH="$SCRIPT_DIR/app/algorithms:$PYTHONPATH" python -c "import utmosv2; print('OK')" 2>/dev/null | grep -q "OK"; then
        echo "   ✅ UTMOS模块已安装"
        echo "      来源: 项目算法目录"
        echo "      位置: $SCRIPT_DIR/app/algorithms/utmos/"
    else
        echo "   ⚠️  UTMOS模块未安装 (可选依赖)"
        echo "      安装命令: pip install -e ./app/algorithms/utmos"
    fi
    echo ""

    # 9. 检查wav2vec2模型 (UTMOS依赖)
    echo "🔍 检查 wav2vec2 模型 (UTMOS依赖)..."
    echo "   说明: facebook/wav2vec2-base (UTMOS的SSL编码器依赖)"
    echo ""
    echo "   检查路径:"
    echo "      项目路径: $SCRIPT_DIR/models/wav2vec2/facebook--wav2vec2-base/"
    echo ""

    local wav2vec2_path="$SCRIPT_DIR/models/wav2vec2/facebook--wav2vec2-base"

    if [ -d "$wav2vec2_path" ] && [ -f "$wav2vec2_path/model.safetensors" ]; then
        echo "   ✅ wav2vec2-base模型已就绪"
        echo "      来源: 项目路径"
        echo "      位置: $wav2vec2_path"
        local wav2vec2_size=$(du -sh "$wav2vec2_path" 2>/dev/null | cut -f1)
        echo "      总大小: $wav2vec2_size"
        if [ -f "$wav2vec2_path/model.safetensors" ]; then
            local model_size=$(du -sh "$wav2vec2_path/model.safetensors" 2>/dev/null | cut -f1)
            echo "      模型文件: model.safetensors ($model_size)"
        fi
    else
        echo "   ❌ wav2vec2-base模型缺失"
        echo "      状态: 未找到"
        echo "      期望路径: $wav2vec2_path"
        echo "      下载命令: python download_wav2vec2_models.py"
        all_ready=false
    fi
    echo ""

    # 10. 检查timm模型 (UTMOS依赖)
    echo "🔍 检查 timm 模型 (UTMOS依赖)..."
    echo "   说明: tf_efficientnetv2_s.in21k_ft_in1k (UTMOS的多谱图模型依赖)"
    echo ""
    echo "   检查路径:"
    echo "      项目路径: $SCRIPT_DIR/models/timm/"
    echo ""

    local timm_model_name="tf_efficientnetv2_s.in21k_ft_in1k"
    local timm_model_path="$SCRIPT_DIR/models/timm/${timm_model_name}.safetensors"

    if [ -f "$timm_model_path" ]; then
        echo "   ✅ timm模型已就绪"
        echo "      模型名称: $timm_model_name"
        echo "      来源: 项目路径"
        echo "      位置: $timm_model_path"
        local timm_size=$(du -sh "$timm_model_path" 2>/dev/null | cut -f1)
        echo "      大小: $timm_size"
    else
        echo "   ❌ timm模型缺失"
        echo "      状态: 未找到"
        echo "      模型名称: $timm_model_name"
        echo "      期望路径: $timm_model_path"
        echo "      说明: 该模型用于UTMOS的多谱图特征提取"
        all_ready=false
    fi
    echo ""

    # ========================
    # 汇总
    # ========================
    echo "================================"
    if $all_ready; then
        echo "  ✅ 所有核心模型已就绪"
    else
        echo "  ⚠️  部分模型缺失"
    fi
    echo "================================"
    echo ""

    return $([ "$all_ready" = true ] && echo 0 || echo 1)
}

# 启动服务

# 停止服务
stop_services() {
    echo "================================"
    echo "  停止 AudioMOS 服务"
    echo "================================"
    echo ""

    local backend_stopped=false

    # 停止 PID 文件记录的后端进程
    if [ -f "$BACKEND_PID_FILE" ]; then
        local backend_pid=$(cat "$BACKEND_PID_FILE")
        if ps -p "$backend_pid" > /dev/null 2>&1; then
            echo "正在停止服务 (PID: $backend_pid)..."
            kill "$backend_pid" 2>/dev/null
            sleep 2
            if ps -p "$backend_pid" > /dev/null 2>&1; then
                kill -9 "$backend_pid" 2>/dev/null
            fi
            echo "✅ 服务已停止"
        else
            echo "服务未运行"
        fi
        rm -f "$BACKEND_PID_FILE"
        backend_stopped=true
    fi

    # 查找残留的 Python 后端进程
    local python_pids=$(pgrep -f "uvicorn.*app.main" 2>/dev/null)
    if [ -n "$python_pids" ]; then
        echo "发现残留进程，正在清理..."
        for pid in $python_pids; do
            echo "  停止进程 (PID: $pid)"
            kill -9 "$pid" 2>/dev/null || true
        done
        backend_stopped=true
    fi

    if ! $backend_stopped; then
        echo "没有运行中的服务"
    fi

    # 清理临时启动文件
    if [ -f "$SCRIPT_DIR/.start_server.py" ]; then
        rm -f "$SCRIPT_DIR/.start_server.py"
    fi

    # 按端口兜底清理（仅清理 LISTEN 状态的进程，避免误杀浏览器等连接方）
    local port="${AUDIOMOS_PORT:-$(read_yaml_value "$CONFIG_FILE" "port" "8002")}"
    local port_pids=$(lsof -ti :"$port" -sTCP:LISTEN 2>/dev/null)
    if [ -n "$port_pids" ]; then
        echo "清理端口 $port 残留进程..."
        for pid in $port_pids; do
            local pname=$(ps -p "$pid" -o comm= 2>/dev/null)
            echo "  清理 (PID: $pid, $pname)"
            kill -9 "$pid" 2>/dev/null || true
        done
        sleep 1
        if lsof -ti :"$port" -sTCP:LISTEN > /dev/null 2>&1; then
            echo "⚠️  警告: 端口 $port 仍有进程残留"
        else
            echo "✅ 端口 $port 已释放"
        fi
    fi

    echo "================================"
    echo ""
}

# 等待端口释放
wait_for_ports() {
    echo ""
    echo "等待端口释放..."
    for port in "${ports[@]}"; do
        local count=0
        while lsof -i :"$port" > /dev/null 2>&1 && [ $count -lt 10 ]; do
            sleep 1
            count=$((count + 1))
        done
        if [ $count -ge 10 ]; then
            echo "⚠️  端口 $port 可能仍被占用"
        else
            echo "✅ 端口 $port 已释放"
        fi
    done
}

# 启动服务（单进程，托管前端静态文件）
start_server() {
    # 解析参数
    local server_port="$BACKEND_PORT"
    local server_host="$BACKEND_HOST"
    
    # 解析 --port 和 --host 参数
    while [[ $# -gt 0 ]]; do
        case $1 in
            --port)
                server_port="$2"
                shift 2
                ;;
            --host)
                server_host="$2"
                shift 2
                ;;
            *)
                shift
                ;;
        esac
    done
    
    echo "================================"
    echo "  启动 AudioMOS 服务"
    echo "================================"
    echo ""
    echo "项目路径: $SCRIPT_DIR"
    echo ""

    # 先启动 AI 听诊依赖服务（audio.cpp，失败不阻塞主服务）
    start_audiocpp

    # 已运行检查：start 语义是确保单一实例，已在运行则报错退出，而非悄悄重启
    # 检测顺序：PID 文件 -> 端口监听（兜底，防止 PID 文件丢失时漏判）
    local existing_pid=""
    if [ -f "$SCRIPT_DIR/.server.pid" ]; then
        existing_pid=$(cat "$SCRIPT_DIR/.server.pid" 2>/dev/null)
        if [ -n "$existing_pid" ] && ps -p "$existing_pid" > /dev/null 2>&1; then
            echo "❌ 服务已在运行 (PID: $existing_pid)"
            echo "   地址: http://$server_host:$server_port"
            echo ""
            echo "如需重启请使用: bash start.sh restart"
            echo "如需停止请使用: bash start.sh stop"
            return 1
        fi
    fi

    local port_pid=$(lsof -ti :"$server_port" -sTCP:LISTEN 2>/dev/null)
    if [ -n "$port_pid" ]; then
        local port_pname=$(ps -p "$port_pid" -o comm= 2>/dev/null)
        echo "❌ 端口 $server_port 已被占用 (PID: $port_pid, $port_pname)"
        echo "   如非本服务残留进程，请先清理: bash start.sh stop"
        return 1
    fi

    echo "配置:"
    echo "  监听地址: $server_host:$server_port"
    echo "  模式: 单服务（托管前端静态文件）"
    echo ""
    
    # 检查虚拟环境
    if [ ! -d ".venv" ]; then
        echo "正在创建虚拟环境..."
        python3 -m venv .venv
    fi
    
    # 激活虚拟环境
    echo "激活虚拟环境..."
    source .venv/bin/activate
    
    # 检查依赖
    if ! pip show fastapi > /dev/null 2>&1; then
        echo "正在安装Python依赖..."
        pip install --upgrade pip
        pip install -r requirements.txt
    fi
    
    # 检查并自动构建前端
    local needs_build=false

    # 检测简化前端（HTML+JS+CSS，无需Node.js构建）
    if [ -f "$SCRIPT_DIR/frontend/static/js/app.js" ] && [ -f "$SCRIPT_DIR/frontend/static/css/app.css" ]; then
        echo "   ✅ 检测到简化前端（HTML+JS+CSS）"
        needs_build=false
    fi

    if [ "$needs_build" = true ]; then
        echo ""
        echo "❌ 前端文件缺失，请确保 frontend/static/ 目录包含完整的前端文件"
        echo "   运行以下命令恢复："
        echo "   git checkout -- frontend/static/"
        return 1
    fi
    
    # 检查模型文件
    echo ""
    check_models
    local models_status=$?
    
    if [ $models_status -ne 0 ]; then
        echo ""
        echo "⚠️  模型检查未通过,是否继续启动? (y/N)"
        read -r response
        if [[ ! "$response" =~ ^[Yy]$ ]]; then
            echo "启动已取消"
            return 1
        fi
        echo "继续启动(部分功能可能不可用)..."
        echo ""
    fi
    
    # 停止已有服务（两个都调用，覆盖所有启动方式）
    stop_services > /dev/null 2>&1
    stop_server > /dev/null 2>&1

    # 启动服务
    echo ""
    echo "启动服务..."

    # ---- 部署环境变量配置 ----
    # 优先级: 环境变量(已设置) > 以下默认值 > 代码内兜底
    # 生产部署前设置:
    #   export AUDIOMOS_SECRET_KEY="$(openssl rand -hex 32)"
    #   export AUDIOMOS_ADMIN_PASSWORD="your-strong-password"
    #   export AUDIOMOS_CORS_ORIGINS="https://your-domain.com"
    export AUDIOMOS_HOST="${AUDIOMOS_HOST:-$server_host}"
    export AUDIOMOS_PORT="${AUDIOMOS_PORT:-$server_port}"
    # 2026-12-21 内存沉积修复：128核机器上 glibc 为多线程各建 64MB malloc arena，
    # 任务/模型加载卸载循环后不归还 OS，三个多月沉积至 9.8GB。
    # 限制 arena 数并收敛 OpenMP 线程（各库默认按物理核数开线程池）。
    export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-4}"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
    # JWT密钥: 如未设置,依次尝试 .env.secret(脚本头部已加载)、config.yaml；
    # 若仍是占位符哨兵则不导出，交由后端启动校验拒绝启动并提示配置真实密钥。
    # 注意：config.yaml 中的 secret_key 已固定为哨兵值（2026-11-21 安全评审修复），
    # 真实密钥只应存在于 .env.secret 或环境变量中。
    if [ -z "$AUDIOMOS_SECRET_KEY" ]; then
        _cfg_key=$(read_yaml_value "$CONFIG_FILE" "secret_key" "")
        if [ -n "$_cfg_key" ] && [ "$_cfg_key" != "__CHANGE_ME_IN_PRODUCTION__" ] && ! [[ "$_cfg_key" == __CHANGE_ME* ]]; then
            export AUDIOMOS_SECRET_KEY="$_cfg_key"
        fi
    fi
    if [ -z "$AUDIOMOS_SECRET_KEY" ]; then
        echo "❌ JWT 签名密钥未配置：请在项目根目录 .env.secret 中设置 AUDIOMOS_SECRET_KEY，"
        echo "   或 export AUDIOMOS_SECRET_KEY=\"\$(openssl rand -hex 32)\""
        return 1
    fi
    # 管理员密码: 如未设置,从config.yaml读取（仅在 CAS 关闭降级登录时需要）
    if [ -z "$AUDIOMOS_ADMIN_PASSWORD" ]; then
        _cfg_pwd=$(read_yaml_value "$CONFIG_FILE" "admin_password" "")
        if [ -n "$_cfg_pwd" ]; then
            export AUDIOMOS_ADMIN_PASSWORD="$_cfg_pwd"
        fi
    fi
    # CORS来源: 仅在显式设置时透传给后端；未设置时由后端按默认策略处理
    if [ -n "$AUDIOMOS_CORS_ORIGINS" ]; then
        export AUDIOMOS_CORS_ORIGINS
    fi

    cd "$SCRIPT_DIR/backend"
    
    # 使用临时Python文件启动，避免shell引号转义问题
    cat > "$SCRIPT_DIR/.start_server.py" << 'PYEOF'
import sys
import os

_script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(_script_dir, 'backend'))
sys.path.insert(0, '.')

import uvicorn
from app.core.logging_config import logger

host = os.environ.get('AUDIOMOS_HOST', '0.0.0.0')
port = int(os.environ.get('AUDIOMOS_PORT', '8002'))

logger.info('=' * 60)
logger.info('AudioMOS 服务启动')
logger.info('=' * 60)
logger.info(f'监听地址: {host}:{port}')

uvicorn.run(
    'app.main:app',
    host=host,
    port=port,
    reload=False,
    access_log=True
)
PYEOF
    
    nohup python "$SCRIPT_DIR/.start_server.py" > "$SCRIPT_DIR/logs/audiomos.log" 2>&1 &
    
    SERVER_PID=$!
    echo "$SERVER_PID" > "$SCRIPT_DIR/.server.pid"
    
    echo "服务已启动, PID: $SERVER_PID"
    
    # 等待服务就绪
    echo ""
    echo "等待服务就绪..."
    local check_count=0
    local max_wait=60
    
    while [ $check_count -lt $max_wait ]; do
        if ! ps -p "$SERVER_PID" > /dev/null 2>&1; then
            echo "❌ 服务进程已退出，启动失败"
            echo "查看日志: tail -n 50 $SCRIPT_DIR/logs/audiomos.log"
            rm -f "$SCRIPT_DIR/.server.pid"
            return 1
        fi
        
    # 健康检查: 如果 host 是 0.0.0.0, 用 127.0.0.1 连接
        local check_host="$server_host"
        if [ "$check_host" = "0.0.0.0" ]; then
            check_host="127.0.0.1"
        fi
        
        if curl -s "http://$check_host:$server_port/health" > /dev/null 2>&1; then
            echo ""
            echo "================================"
            echo "  ✅ AudioMOS 启动成功!"
            echo "================================"
            echo ""
            echo "🌐 访问地址: http://$server_host:$server_port"
            echo "📚 API文档:  http://$server_host:$server_port/docs"
            echo ""
            echo "登录方式:"
            echo "  CAS 已启用 → 请使用 TP-LINK 内网账号登录"
            echo "  CAS 已关闭 → 使用本地管理员账号（密码见 AUDIOMOS_ADMIN_PASSWORD 配置）"
            echo ""
            return 0
        fi
        
        sleep 1
        check_count=$((check_count + 1))
        printf "\r  检查中... %d/%d 秒" "$check_count" "$max_wait"
    done
    
    echo ""
    echo "⚠️  服务启动超时，可能仍在初始化中"
    echo "查看日志: tail -f $SCRIPT_DIR/logs/audiomos.log"
    return 0
}

# 停止服务
stop_server() {
    local pid_stopped=false

    if [ -f "$SCRIPT_DIR/.server.pid" ]; then
        local pid=$(cat "$SCRIPT_DIR/.server.pid")
        if ps -p "$pid" > /dev/null 2>&1; then
            echo "停止服务 (PID: $pid)..."
            # 先尝试温和终止
            kill "$pid" 2>/dev/null
            # 等待进程结束，最多等待5秒
            local count=0
            while ps -p "$pid" > /dev/null 2>&1 && [ $count -lt 5 ]; do
                sleep 1
                count=$((count + 1))
            done
            # 如果还在运行，强制终止
            if ps -p "$pid" > /dev/null 2>&1; then
                echo "  进程未响应，强制终止..."
                kill -9 "$pid" 2>/dev/null
                sleep 1
            fi
            # 验证进程是否已终止
            if ps -p "$pid" > /dev/null 2>&1; then
                echo "⚠️  警告: 进程 $pid 可能仍在运行"
            else
                echo "✅ 服务已停止"
                pid_stopped=true
            fi
        else
            pid_stopped=true
        fi
        rm -f "$SCRIPT_DIR/.server.pid"
    fi

    # 额外检查：查找并停止所有项目相关的 Python 服务进程
    if [ "$pid_stopped" = false ]; then
        local python_pids=$(pgrep -f "uvicorn.*app.main:app" | while read pid; do
            if pwdx "$pid" 2>/dev/null | grep -q "$SCRIPT_DIR/backend"; then
                echo "$pid"
            fi
        done)

        if [ -n "$python_pids" ]; then
            echo "发现残留的服务进程，正在停止..."
            for pid in $python_pids; do
                echo "  停止 Python 进程 (PID: $pid)"
                kill -9 "$pid" 2>/dev/null || true
            done
        fi
    fi

    # 最后手段: 按端口清理（仅 LISTEN 状态的进程）
    local port="${AUDIOMOS_PORT:-$(read_yaml_value "$CONFIG_FILE" "port" "8002")}"
    local port_pids=$(lsof -ti :"$port" -sTCP:LISTEN 2>/dev/null)
    if [ -n "$port_pids" ]; then
        echo "清理端口 $port 残留进程..."
        for pid in $port_pids; do
            local pname=$(ps -p "$pid" -o comm= 2>/dev/null)
            echo "  清理 (PID: $pid, $pname)"
            kill -9 "$pid" 2>/dev/null || true
        done
        sleep 1
        if lsof -ti :"$port" -sTCP:LISTEN > /dev/null 2>&1; then
            echo "⚠️  警告: 端口 $port 仍有进程残留，请手动检查"
        else
            echo "✅ 端口 $port 已释放"
        fi
    fi
}

# 重启服务
restart_services() {
    echo "================================"
    echo "  重启 AudioMOS 服务"
    echo "================================"
    echo ""
    stop_services
    stop_server
    stop_audiocpp
    sleep 2
    start_server "$@"
}

# 创建日志目录
mkdir -p "$SCRIPT_DIR/logs"

# 主逻辑
case "${1:-start}" in
    start)
        shift
        start_server "$@"
        ;;
    stop)
        stop_services
        stop_server
        stop_audiocpp
        # 最后手段：直接清理占用配置端口的进程（仅 LISTEN 状态）
        _port="${AUDIOMOS_PORT:-$(read_yaml_value "$CONFIG_FILE" "port" "8002")}"
        _port_pids=$(lsof -ti :"$_port" -sTCP:LISTEN 2>/dev/null)
        if [ -n "$_port_pids" ]; then
            echo "发现端口 $_port 仍有进程占用，强制清理..."
            for _pid in $_port_pids; do
                _pname=$(ps -p "$_pid" -o comm= 2>/dev/null)
                echo "  清理进程 (PID: $_pid, $_pname)"
                kill -9 "$_pid" 2>/dev/null || true
            done
            sleep 1
            if lsof -ti :"$_port" -sTCP:LISTEN > /dev/null 2>&1; then
                echo "⚠️  警告: 端口 $_port 仍有进程残留"
            else
                echo "✅ 端口 $_port 已释放"
            fi
        fi
        unset _port _port_pids _pid _pname
        echo ""
        echo "================================"
        echo "  服务已停止"
        echo "================================"
        echo ""
        ;;
    restart)
        stop_services
        stop_server
        stop_audiocpp
        sleep 2
        shift
        start_server "$@"
        ;;
    status)
        show_status
        audiocpp_status
        # 检查服务状态
        if [ -f "$SCRIPT_DIR/.server.pid" ]; then
            _pid=$(cat "$SCRIPT_DIR/.server.pid")
            if ps -p "$_pid" > /dev/null 2>&1; then
                echo ""
                echo "服务:"
                echo "  ✅ 运行中 (PID: $_pid)"
            fi
        fi
        unset _pid
        ;;
    models)
        check_models
        ;;
    help|--help|-h)
        show_help
        ;;
    *)
        echo "未知命令: $1"
        echo ""
        show_help
        exit 1
        ;;
esac

