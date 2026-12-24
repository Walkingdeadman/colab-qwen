#!/bin/bash
# 在 Colab 运行时里执行：获取/编译新版 llama.cpp (qwen4)、下载双分片模型 + 视觉权重、启动服务。
# 由 mac/up.sh 通过 colab exec 在后台调用；进度写在 /content/logs/status。
# 可用环境变量覆盖：QUANT、CTX、ENABLE_MTP、DISABLE_VISION、REPO、RELEASE_TAG、HF_REPO、HF_TOKEN。
set -uo pipefail

HF_REPO=${HF_REPO:-SC117/Qwen4-35B-A3B-abliterated-UD-GGUF}
MMPROJ=${MMPROJ:-mmproj-BF16.gguf}
MODEL_ALIAS=${MODEL_ALIAS:-Qwen4-35B-A3B-abliterated}
REPO=${REPO:-}
RELEASE_TAG=${RELEASE_TAG:-llama-bin-qwen4}
ENABLE_MTP=${ENABLE_MTP:-0}
DISABLE_VISION=${DISABLE_VISION:-}
KV_TYPE=${KV_TYPE:-}

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
LOG=/content/logs
BIN=/content/llama-bin
MODELS=/content/models
mkdir -p "$LOG" "$MODELS"

# Colab 的显卡驱动库（libcuda）在 /usr/lib64-nvidia，只在 notebook 内核环境里配了路径。
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}
status() { echo "$*" >"$LOG/status"; echo "[$(date +%T)] $*"; }

API_KEY=$(cat /content/.qwen_key 2>/dev/null) || { status "FAILED 没有 /content/.qwen_key"; exit 1; }

# 只为当前这张卡编译（A100=80、L4=89、T4=75、H100=90），按架构缓存。
SM=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
RAM_MIB=$(awk '/MemTotal/ {printf "%d", $2/1024}' /proc/meminfo)

# 按显存自动挑量化和上下文（Shard 1 进显存，Shard 2 PLE 固定在系统内存）：
# - A100 80G / H100 (≥70G): UD-Q8_K_XL (37.75G + 20.27G) @ 128K
# - A100 40G        (≥38G): UD-Q5_K_XL (25.93G + 14.31G) @ 128K
# - L4 24G          (≥22G): UD-IQ4_XS  (19.11G + 10.73G) @ 64K
# - T4 16G          (<22G): UD-IQ2_XS  (12.06G + 10.73G) @ 32K
if [[ -z "${QUANT:-}" ]]; then
    if (( VRAM >= 70000 )); then
        QUANT=UD-Q8_K_XL; CTX=${CTX:-262144}; KV_TYPE=${KV_TYPE:-q8_0}; DISABLE_VISION=${DISABLE_VISION:-0}
    elif (( VRAM >= 38000 )); then
        QUANT=UD-Q4_K_XL; CTX=${CTX:-524288}; KV_TYPE=${KV_TYPE:-q8_0}; DISABLE_VISION=${DISABLE_VISION:-1}
    elif (( VRAM >= 22000 )); then
        QUANT=UD-IQ4_XS; CTX=${CTX:-131072}; KV_TYPE=${KV_TYPE:-q8_0}; DISABLE_VISION=${DISABLE_VISION:-1}
    else
        QUANT=UD-IQ2_XS; CTX=${CTX:-32768}; KV_TYPE=${KV_TYPE:-q8_0}; DISABLE_VISION=${DISABLE_VISION:-1}
    fi
fi
CTX=${CTX:-131072}
KV_TYPE=${KV_TYPE:-q8_0}
DISABLE_VISION=${DISABLE_VISION:-0}

MODEL_SHARD1="${QUANT}/Qwen4-35B-A3B-abliterated-${QUANT}-00001-of-00002.gguf"
MODEL_SHARD2="${QUANT}/Qwen4-35B-A3B-abliterated-${QUANT}-00002-of-00002.gguf"

echo "SM=sm${SM} VRAM=${VRAM}MiB RAM=${RAM_MIB}MiB QUANT=${QUANT} CTX=${CTX} MTP=${ENABLE_MTP} VISION=$((1 - DISABLE_VISION))"
if (( RAM_MIB < 16000 )); then
    echo "WARNING: 系统内存仅 ${RAM_MIB}MiB，加载 Shard 2 PLE (≥10.7GiB) 可能吃紧，建议优先使用 L4 或 A100。"
fi

# 检查 llama-server 是否可用且支持 qwen4（需要 llama.cpp >= b12971 / PR #33626）
llama_ready() {
    [[ -x "$BIN/llama-server" ]] || return 1
    LD_LIBRARY_PATH="$BIN:$LD_LIBRARY_PATH" "$BIN/llama-server" --version >/dev/null 2>&1 || return 1
    grep -aqs "qwen4" "$BIN/libllama.so" "$BIN/llama-server" 2>/dev/null
}

# 1. 并行下载模型双分片（+ 可选视觉权重）
rm -f "$LOG/dl.ok"
DL_FILES=("$MODEL_SHARD1" "$MODEL_SHARD2")
if [[ "$DISABLE_VISION" != "1" ]]; then
    DL_FILES+=("$MMPROJ")
fi

status "DOWNLOADING 模型 ${QUANT} (${#DL_FILES[@]} 个文件)"
pip -q install -U huggingface_hub hf_xet >/dev/null 2>&1
(
    hf download "$HF_REPO" "${DL_FILES[@]}" --local-dir "$MODELS" >"$LOG/dl.log" 2>&1 \
        && [[ -f "$MODELS/$MODEL_SHARD1" && -f "$MODELS/$MODEL_SHARD2" ]] \
        && touch "$LOG/dl.ok"
) &
DL_PID=$!

# 2. 获取支持 qwen4 的 llama-server（本地预传缓存 → 官方预编译 CUDA 12.8 包（~5秒免编译！）→ 可选自定义 Releases → 源码兜底编译）
LLAMA_BUILD=${LLAMA_BUILD:-b13056}
extract_bin_tar() {
    local tarfile="$1" tmp
    tmp=$(mktemp -d)
    if tar -xzf "$tarfile" -C "$tmp" 2>/dev/null; then
        local srv
        srv=$(find "$tmp" -name llama-server -type f | head -1)
        if [[ -n "$srv" ]]; then
            mkdir -p "$BIN"
            cp -a "$(dirname "$srv")/." "$BIN/"
            chmod +x "$BIN/llama-server"
        else
            # 可能是 cudart 等纯 .so 运行时包
            mkdir -p "$BIN"
            find "$tmp" -type f -name '*.so*' -exec cp -a {} "$BIN/" \;
        fi
    fi
    rm -rf "$tmp"
}

if ! llama_ready; then
    if [[ -s /content/llama-bin.tar.gz ]]; then
        rm -rf "$BIN" && mkdir -p "$BIN"
        extract_bin_tar /content/llama-bin.tar.gz
        llama_ready && echo "已从预传缓存加载 llama-server (sm${SM})"
    fi
fi

if ! llama_ready; then
    status "DOWNLOADING 官方预编译 llama.cpp ${LLAMA_BUILD} (CUDA 12.8，免编译)"
    rm -rf "$BIN" && mkdir -p "$BIN"
    OFF_BASE="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_BUILD}"
    if curl -fsSL "${OFF_BASE}/llama-${LLAMA_BUILD}-bin-ubuntu-cuda-12.8-x64.tar.gz" -o /content/llama-official.tar.gz \
        && curl -fsSL "${OFF_BASE}/cudart-llama-${LLAMA_BUILD}-bin-ubuntu-cuda-12.8-x64.tar.gz" -o /content/cudart-official.tar.gz; then
        extract_bin_tar /content/llama-official.tar.gz
        extract_bin_tar /content/cudart-official.tar.gz
        rm -f /content/llama-official.tar.gz /content/cudart-official.tar.gz
        llama_ready && echo "已直接加载官方预编译 llama.cpp ${LLAMA_BUILD}，跳过源码编译！"
    fi
fi

if ! llama_ready && [[ -n "$REPO" ]]; then
    BIN_URL="https://github.com/${REPO}/releases/download/${RELEASE_TAG}/llama-bin-sm${SM}.tar.gz"
    if curl -fsSL "$BIN_URL" -o /content/llama-bin.tar.gz; then
        rm -rf "$BIN" && mkdir -p "$BIN"
        extract_bin_tar /content/llama-bin.tar.gz
        llama_ready && echo "已从 Releases (${REPO}@${RELEASE_TAG}) 取到 llama-server (sm${SM})"
    fi
fi

if ! llama_ready; then
    status "BUILDING 预编译包不兼容，回退源码编译 llama.cpp sm${SM}（限 4 线程防 OOM）"
    rm -rf "$BIN" /content/llama.cpp /content/llama-bin.tar.gz
    export PATH=/usr/local/cuda/bin:$PATH CUDACXX=/usr/local/cuda/bin/nvcc
    BUILD_JOBS=$(( $(nproc) > 4 ? 4 : $(nproc) ))
    git clone --depth 1 https://github.com/ggml-org/llama.cpp /content/llama.cpp >"$LOG/build.log" 2>&1 \
    && cmake -S /content/llama.cpp -B /content/llama.cpp/build -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="$SM" -DLLAMA_CURL=OFF >>"$LOG/build.log" 2>&1 \
    && nice -n 10 cmake --build /content/llama.cpp/build --config Release -j "$BUILD_JOBS" --target llama-server >>"$LOG/build.log" 2>&1 \
    || { status "FAILED 编译失败，见 $LOG/build.log"; exit 1; }
    mkdir -p "$BIN" && cp -a /content/llama.cpp/build/bin/. "$BIN/"
    tar -czf /content/llama-bin.tar.gz -C "$BIN" .
    echo "$SM" >"$LOG/need_upload"
    llama_ready || { status "FAILED 编译出的 llama-server 缺少 qwen4 支持，见 $LOG/build.log"; exit 1; }
fi

# 确保前置代理所需 Python 依赖存在
python3 -c "import uvicorn, httpx" 2>/dev/null || pip -q install uvicorn httpx >/dev/null 2>&1

status "DOWNLOADING 等模型下载完 (${QUANT})"
wait "$DL_PID"
[[ -f "$LOG/dl.ok" ]] || { status "FAILED 模型下载失败，见 $LOG/dl.log"; exit 1; }

status "LOADING 加载模型 ${QUANT} (ctx=${CTX})"
pkill -x llama-server 2>/dev/null || true
pkill -f 'tool_sanitizer:app' 2>/dev/null || true
sleep 2

SERVER_ARGS=(
    -m "$MODELS/$MODEL_SHARD1"
    -ot "per_layer_token_embd=CPU"
    --fit on
    --host 127.0.0.1
    --port 8000
    -c "$CTX"
    --parallel 1
    --flash-attn on
    -ctk "$KV_TYPE"
    -ctv "$KV_TYPE"
    --jinja
    --no-context-shift
    --temp 0.6
    --top-p 0.95
    --top-k 20
    --presence-penalty 1.5
    --alias "$MODEL_ALIAS"
    --api-key "$API_KEY"
)
if LD_LIBRARY_PATH="$BIN:$LD_LIBRARY_PATH" "$BIN/llama-server" --help 2>&1 | grep -q -- '--reasoning-budget'; then
    SERVER_ARGS+=(--reasoning-budget "${REASONING_BUDGET:-4096}")
fi
if [[ "$DISABLE_VISION" != "1" && -f "$MODELS/$MMPROJ" ]]; then
    SERVER_ARGS+=(--mmproj "$MODELS/$MMPROJ")
fi
if [[ "$ENABLE_MTP" == "1" ]]; then
    SERVER_ARGS+=(--spec-type draft-mtp)
fi

cd /content
LD_LIBRARY_PATH="$BIN:$LD_LIBRARY_PATH" setsid nohup "$BIN/llama-server" \
    "${SERVER_ARGS[@]}" \
    >"$LOG/server.log" 2>&1 </dev/null &

SANITIZER_UPSTREAM=http://127.0.0.1:8000 setsid nohup python3 -m uvicorn --app-dir "$HERE" \
    --host 127.0.0.1 --port 8001 --no-access-log tool_sanitizer:app \
    >"$LOG/sanitizer.log" 2>&1 </dev/null &

for _ in $(seq 1 120); do
    if curl -fs -m 2 http://127.0.0.1:8000/health >/dev/null; then
        status "READY ${QUANT} ctx=${CTX} sm=${SM}"
        exit 0
    fi
    pgrep -x llama-server >/dev/null || { status "FAILED llama-server 退出，见 $LOG/server.log"; exit 1; }
    sleep 5
done

status "FAILED 加载超时，见 $LOG/server.log"
exit 1
