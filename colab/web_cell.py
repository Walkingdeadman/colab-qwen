# 在 Colab 网页版的代码格里整段粘贴运行（先在右上角「更改运行时类型」选好 L4 或 A100）。
# 功能：自动部署 SC117/Qwen4-35B-A3B-abliterated-UD-GGUF（按显存选量化），并通过 Cloudflare 临时隧道提供接口。
# 本脚本完全自包含，不依赖外部 GitHub 仓库。
import os, re, secrets, subprocess, time

# 暴露方式：
# - "http"（默认，最省事）：直接生成 https://xxx.trycloudflare.com/v1（受 128 位随机 API Key 保护），客户端直填，本机免装任何工具
# - "ssh" ：只暴露 SSH，需在本机用 cloudflared + ssh 做端口转发
EXPOSE_MODE = "http"
# 仅 EXPOSE_MODE="ssh" 时可选：填入你自己的 SSH 公钥（留空则仅使用本次生成的随机 root 密码）
SSH_PUBKEY = ""
# 可选：覆盖部署参数，如 {"QUANT": "UD-IQ4_XS", "CTX": "65536", "ENABLE_MTP": "0", "DISABLE_VISION": "0"}
EXTRA_ENV = {}

BOOTSTRAP_SH = r'''#!/bin/bash
set -uo pipefail
HF_REPO=${HF_REPO:-SC117/Qwen4-35B-A3B-abliterated-UD-GGUF}
MMPROJ=${MMPROJ:-mmproj-BF16.gguf}
MODEL_ALIAS=${MODEL_ALIAS:-Qwen4-35B-A3B-abliterated}
ENABLE_MTP=${ENABLE_MTP:-0}
DISABLE_VISION=${DISABLE_VISION:-0}
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
LOG=/content/logs
BIN=/content/llama-bin
MODELS=/content/models
mkdir -p "$LOG" "$MODELS"
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}
status() { echo "$*" >"$LOG/status"; echo "[$(date +%T)] $*"; }

API_KEY=$(cat /content/.qwen_key 2>/dev/null) || { status "FAILED 没有 /content/.qwen_key"; exit 1; }
SM=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [[ -z "${QUANT:-}" ]]; then
    if (( VRAM >= 70000 )); then QUANT=UD-Q8_K_XL; CTX=${CTX:-131072}
    elif (( VRAM >= 38000 )); then QUANT=UD-Q5_K_XL; CTX=${CTX:-131072}
    elif (( VRAM >= 22000 )); then QUANT=UD-IQ4_XS; CTX=${CTX:-65536}
    else QUANT=UD-IQ2_XS; CTX=${CTX:-32768}
    fi
fi
CTX=${CTX:-65536}
MODEL_SHARD1="${QUANT}/Qwen4-35B-A3B-abliterated-${QUANT}-00001-of-00002.gguf"
MODEL_SHARD2="${QUANT}/Qwen4-35B-A3B-abliterated-${QUANT}-00002-of-00002.gguf"

llama_ready() {
    [[ -x "$BIN/llama-server" ]] || return 1
    LD_LIBRARY_PATH="$BIN:$LD_LIBRARY_PATH" "$BIN/llama-server" --version >/dev/null 2>&1 || return 1
    grep -aqs "qwen4" "$BIN/libllama.so" "$BIN/llama-server" 2>/dev/null
}

rm -f "$LOG/dl.ok"
DL_FILES=("$MODEL_SHARD1" "$MODEL_SHARD2")
[[ "$DISABLE_VISION" != "1" ]] && DL_FILES+=("$MMPROJ")
status "DOWNLOADING 模型 ${QUANT}"
pip -q install -U huggingface_hub hf_xet >/dev/null 2>&1
( hf download "$HF_REPO" "${DL_FILES[@]}" --local-dir "$MODELS" >"$LOG/dl.log" 2>&1 \
    && [[ -f "$MODELS/$MODEL_SHARD1" && -f "$MODELS/$MODEL_SHARD2" ]] \
    && touch "$LOG/dl.ok" ) &
DL_PID=$!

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
            mkdir -p "$BIN"
            find "$tmp" -type f -name '*.so*' -exec cp -a {} "$BIN/" \;
        fi
    fi
    rm -rf "$tmp"
}

if ! llama_ready; then
    status "DOWNLOADING 官方预编译 llama.cpp ${LLAMA_BUILD} (CUDA 12.8，免编译)"
    rm -rf "$BIN" && mkdir -p "$BIN"
    OFF_BASE="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_BUILD}"
    if curl -fsSL "${OFF_BASE}/llama-${LLAMA_BUILD}-bin-ubuntu-cuda-12.8-x64.tar.gz" -o /content/llama-official.tar.gz \
        && curl -fsSL "${OFF_BASE}/cudart-llama-${LLAMA_BUILD}-bin-ubuntu-cuda-12.8-x64.tar.gz" -o /content/cudart-official.tar.gz; then
        extract_bin_tar /content/llama-official.tar.gz
        extract_bin_tar /content/cudart-official.tar.gz
        rm -f /content/llama-official.tar.gz /content/cudart-official.tar.gz
    fi
fi

if ! llama_ready; then
    status "BUILDING 预编译包不兼容，回退源码编译 llama.cpp sm${SM}（限 4 线程防 OOM）"
    rm -rf "$BIN" /content/llama.cpp
    export PATH=/usr/local/cuda/bin:$PATH CUDACXX=/usr/local/cuda/bin/nvcc
    BUILD_JOBS=$(( $(nproc) > 4 ? 4 : $(nproc) ))
    git clone --depth 1 https://github.com/ggml-org/llama.cpp /content/llama.cpp >"$LOG/build.log" 2>&1 \
    && cmake -S /content/llama.cpp -B /content/llama.cpp/build -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="$SM" -DLLAMA_CURL=OFF >>"$LOG/build.log" 2>&1 \
    && nice -n 10 cmake --build /content/llama.cpp/build --config Release -j "$BUILD_JOBS" --target llama-server >>"$LOG/build.log" 2>&1 \
    || { status "FAILED 编译失败，见 $LOG/build.log"; exit 1; }
    mkdir -p "$BIN" && cp -a /content/llama.cpp/build/bin/. "$BIN/"
fi

python3 -c "import uvicorn, httpx" 2>/dev/null || pip -q install uvicorn httpx >/dev/null 2>&1
status "DOWNLOADING 等模型下载完 (${QUANT})"
wait "$DL_PID"
[[ -f "$LOG/dl.ok" ]] || { status "FAILED 模型下载失败，见 $LOG/dl.log"; exit 1; }

status "LOADING 加载模型 ${QUANT} (ctx=${CTX})"
pkill -x llama-server 2>/dev/null || true
pkill -f 'tool_sanitizer:app' 2>/dev/null || true
sleep 2

SERVER_ARGS=(
    -m "$MODELS/$MODEL_SHARD1" -ot "per_layer_token_embd=CPU" --fit on
    --host 127.0.0.1 --port 8000 -c "$CTX" --parallel 1 --flash-attn on
    -ctk q8_0 -ctv q8_0 --jinja --no-context-shift
    --alias "$MODEL_ALIAS" --api-key "$API_KEY"
)
[[ "$DISABLE_VISION" != "1" && -f "$MODELS/$MMPROJ" ]] && SERVER_ARGS+=(--mmproj "$MODELS/$MMPROJ")
[[ "$ENABLE_MTP" == "1" ]] && SERVER_ARGS+=(--spec-type draft-mtp)

cd /content
LD_LIBRARY_PATH="$BIN:$LD_LIBRARY_PATH" setsid nohup "$BIN/llama-server" "${SERVER_ARGS[@]}" >"$LOG/server.log" 2>&1 </dev/null &
SANITIZER_UPSTREAM=http://127.0.0.1:8000 setsid nohup python3 -m uvicorn --app-dir "$HERE" \
    --host 127.0.0.1 --port 8001 --no-access-log tool_sanitizer:app >"$LOG/sanitizer.log" 2>&1 </dev/null &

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
'''

TOOL_SANITIZER_PY = r'''import json, os, httpx

UPSTREAM = os.environ.get("SANITIZER_UPSTREAM", "http://127.0.0.1:8000")
STRIP = {
    "maxLength", "minLength", "maxItems", "minItems", "maximum", "minimum",
    "exclusiveMaximum", "exclusiveMinimum", "pattern", "maxProperties",
    "minProperties", "multipleOf", "uniqueItems",
}
HOP = {"host", "content-length", "connection", "transfer-encoding", "keep-alive"}
client = httpx.AsyncClient(base_url=UPSTREAM, timeout=httpx.Timeout(3600, connect=30))

def strip(node, in_properties=False):
    if isinstance(node, dict):
        if in_properties:
            return {k: strip(v) for k, v in node.items()}
        out = {}
        for k, v in node.items():
            if k in STRIP and not isinstance(v, dict):
                continue
            out[k] = strip(v, in_properties=(k == "properties" and isinstance(v, dict)))
        return out
    if isinstance(node, list):
        return [strip(x) for x in node]
    return node

async def app(scope, receive, send):
    if scope["type"] != "http":
        return
    body = b""
    while True:
        msg = await receive()
        body += msg.get("body", b"")
        if not msg.get("more_body"):
            break
    if body:
        try:
            data = json.loads(body)
            if isinstance(data, dict) and data.get("tools"):
                data["tools"] = strip(data["tools"])
                body = json.dumps(data, ensure_ascii=False).encode()
        except ValueError:
            pass
    headers = [(k.decode(), v.decode()) for k, v in scope["headers"] if k.decode().lower() not in HOP]
    headers.append(("host", UPSTREAM.split("://", 1)[1]))
    path = scope["path"] + (("?" + scope["query_string"].decode()) if scope["query_string"] else "")
    req = client.build_request(scope["method"], path, headers=headers, content=body)
    resp = await client.send(req, stream=True)
    try:
        await send({
            "type": "http.response.start",
            "status": resp.status_code,
            "headers": [(k.encode(), v.encode()) for k, v in resp.headers.items() if k.lower() not in HOP],
        })
        async for chunk in resp.aiter_raw():
            await send({"type": "http.response.body", "body": chunk, "more_body": True})
        await send({"type": "http.response.body", "body": b""})
    finally:
        await resp.aclose()
'''

def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)

os.makedirs("/content/logs", exist_ok=True)
os.makedirs("/content/colab-qwen/colab", exist_ok=True)
for p in ("/content/logs/status", "/content/logs/dl.ok", "/content/logs/cf.log"):
    if os.path.exists(p):
        os.remove(p)

# 1. 写入脚本和 API Key，后台部署模型
api_key = "sk-colab-" + secrets.token_hex(16)
open("/content/.qwen_key", "w").write(api_key)
os.chmod("/content/.qwen_key", 0o600)
open("/content/colab-qwen/colab/bootstrap.sh", "w").write(BOOTSTRAP_SH)
os.chmod("/content/colab-qwen/colab/bootstrap.sh", 0o755)
open("/content/colab-qwen/colab/tool_sanitizer.py", "w").write(TOOL_SANITIZER_PY)

env = os.environ.copy()
env.update(EXTRA_ENV)
subprocess.Popen(
    "exec setsid nohup bash /content/colab-qwen/colab/bootstrap.sh >/content/logs/bootstrap.log 2>&1 </dev/null",
    shell=True,
    env=env,
)

# 2. 等待模型就绪（先等模型加载完成再拉起隧道，减少空闲暴露时间）
last = ""
while True:
    try:
        st = open("/content/logs/status").read().strip()
    except FileNotFoundError:
        st = "STARTING"
    if st != last:
        print(time.strftime("%H:%M:%S"), st, flush=True)
        last = st
    if st.startswith(("READY", "FAILED")):
        break
    time.sleep(10)

if last.startswith("FAILED"):
    for name in ("bootstrap.log", "build.log", "dl.log", "server.log", "sanitizer.log"):
        p = f"/content/logs/{name}"
        if os.path.exists(p) and os.path.getsize(p) > 0:
            print(f"\n=== {name} (末尾 20 行) ===")
            print("\n".join(open(p, errors="replace").read().splitlines()[-20:]))
else:
    # 3. 模型就绪后再启动 Cloudflare 临时隧道
    sh("cd /content && [ -x cloudflared ] || { curl -sL -o cloudflared "
       "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x cloudflared; }")
    sh("pkill -x cloudflared 2>/dev/null || true")

    root_pw = None
    if EXPOSE_MODE == "ssh":
        root_pw = secrets.token_urlsafe(12)
        sh("apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y openssh-server >/dev/null")
        sh("mkdir -p /root/.ssh /run/sshd && chmod 700 /root/.ssh")
        if SSH_PUBKEY.strip():
            with open("/root/.ssh/authorized_keys", "a") as f:
                f.write(SSH_PUBKEY.strip() + "\n")
            os.chmod("/root/.ssh/authorized_keys", 0o600)
        sh(f"echo 'root:{root_pw}' | chpasswd")
        sh("printf 'PermitRootLogin yes\\nPasswordAuthentication yes\\nClientAliveInterval 30\\n' "
           ">/etc/ssh/sshd_config.d/colab.conf && /usr/sbin/sshd")
        cf_target = "ssh://localhost:22"
    else:
        cf_target = "http://127.0.0.1:8001"

    subprocess.Popen(
        f"cd /content && exec setsid nohup ./cloudflared tunnel --no-autoupdate --url {cf_target} "
        ">/content/logs/cf.log 2>&1 </dev/null",
        shell=True,
    )
    cf_host = None
    for _ in range(40):
        time.sleep(3)
        try:
            m = re.search(r"https://([a-z0-9-]+\.trycloudflare\.com)", open("/content/logs/cf.log").read())
        except FileNotFoundError:
            m = None
        if m:
            cf_host = m.group(1)
            break

    if EXPOSE_MODE == "ssh":
        print(f"""
==========================================
状态     : {last}
SSH 地址 : {cf_host}
root 密码: {root_pw}
API Key  : {api_key}
模型名   : Qwen4-35B-A3B-abliterated
隧道命令 : ssh -N -o ProxyCommand="cloudflared access ssh --hostname {cf_host}" -L 8089:127.0.0.1:8001 root@{cf_host}
==========================================
""")
    else:
        print(f"""
==========================================
状态     : {last}
Base URL : https://{cf_host}/v1
API Key  : {api_key}
模型名   : Qwen4-35B-A3B-abliterated
==========================================
""")
