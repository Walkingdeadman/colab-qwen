#!/bin/bash
# 一键开机：开 Colab GPU → 同步本机部署脚本 → 启动 Qwen4-35B-A3B → 建本地隧道 → 打印客户端填法。
# 用法：mac/up.sh [L4|A100|T4 ...]，不带参数默认按 L4 → A100 依次尝试（最省计算单元）。
# 可选环境变量：QUANT、CTX、ENABLE_MTP=1、DISABLE_VISION=1、LOCAL_PORT=8089、REPO=user/repo、HF_TOKEN。
set -euo pipefail

COLAB=${COLAB:-$(command -v colab 2>/dev/null || echo "$HOME/.local/bin/colab")}
[[ -x "$COLAB" ]] || { echo "未找到 colab CLI：$COLAB（请先执行 uv tool install google-colab-cli && colab sessions）"; exit 1; }

SESSION=${SESSION:-colab}
REPO=${REPO:-}
RELEASE_TAG=${RELEASE_TAG:-llama-bin-qwen4}
MODEL_ALIAS=${MODEL_ALIAS:-Qwen4-35B-A3B-abliterated}
CONF=$HOME/.config/colab-qwen
CACHE_DIR=$CONF/cache/qwen4
KEY_FILE=$CONF/key
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$HERE/.." && pwd)
LOCAL_PORT=${LOCAL_PORT:-18089}
GPUS=("$@"); (( ${#GPUS[@]} )) || GPUS=(L4 A100)

mkdir -p "$CONF" "$CACHE_DIR"; chmod 700 "$CONF"
[[ -s "$KEY_FILE" ]] || { echo "sk-colab-$(openssl rand -hex 16)" >"$KEY_FILE"; chmod 600 "$KEY_FILE"; }
API_KEY=$(cat "$KEY_FILE")

# 在运行时里跑一段 Python（加 timeout 防止 WebSocket 丢回复时永久卡死）。
run_py() {
    local f; f=$(mktemp "$CONF/exec.XXXXXX.py")
    cat >"$f"
    timeout "${EXEC_TIMEOUT:-45}" "$COLAB" exec -s "$SESSION" -f "$f" 2>&1 | grep -v '^\[colab\]' || true
    rm -f "$f"
}

# 1. 开机（已有同名会话就复用）
if "$COLAB" sessions 2>/dev/null | grep -qE "^\[$SESSION\] (gpu|tpu|cpu)-"; then
    echo "复用已有会话 $SESSION"
else
    ok=0
    # 分配请求超时时 Colab 那边可能已经开出机器，CLI 不认识（sessions 里显示 [?]），
    # 不释放会一直扣费。只释放本次尝试期间新冒出来的，不碰网页上开的。
    orphans() { "$COLAB" sessions 2>/dev/null | sed -n 's/^\[?\] \([^ ]*\) .*/\1/p' | sort; }
    release_new_orphans() {
        local ep
        for ep in $(comm -13 <(echo "$1") <(orphans)); do
            echo "释放超时留下的机器 $ep"
            "$(dirname "$(readlink "$COLAB" || echo "$COLAB")")/python" -c \
                "from colab_cli.common import state; state.client.unassign('$ep')" 2>/dev/null \
            || "$HOME/.local/share/uv/tools/google-colab-cli/bin/python" -c \
                "from colab_cli.common import state; state.client.unassign('$ep')" 2>/dev/null || true
        done
    }
    for g in "${GPUS[@]}"; do
        for try in 1 2 3; do  # 卡紧张时分配请求常超时，重试几次
            echo "尝试开 $g（第 $try 次）..."
            before=$(orphans)
            if "$COLAB" new -s "$SESSION" --gpu "$g" 2>&1 | grep -E '^\[colab\]' \
                && "$COLAB" sessions 2>/dev/null | grep -qE "^\[$SESSION\] (gpu|tpu|cpu)-"; then
                ok=1; break 2
            fi
            sleep 10
            release_new_orphans "$before"
        done
    done
    (( ok )) || { echo "开不到 GPU：${GPUS[*]}"; exit 1; }
fi
"$COLAB" status -s "$SESSION" | tail -1 || true

# 2. 检查 GPU 架构；若本机已有同架构编译缓存，先上传到 Colab 省掉 ~8 分钟编译时间
gpu_sm=$(run_py <<'EOF'
import subprocess
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True
).splitlines()[0].strip().replace(".", "")
print(out)
EOF
)
gpu_sm=$(echo "$gpu_sm" | tr -cd '0-9')
LOCAL_BIN="$CACHE_DIR/llama-bin-sm${gpu_sm}.tar.gz"
if [[ -n "$gpu_sm" && -s "$LOCAL_BIN" ]]; then
    echo "发现本机编译缓存 $LOCAL_BIN，上传到 Colab ..."
    "$COLAB" upload -s "$SESSION" "$LOCAL_BIN" /content/llama-bin.tar.gz \
        || echo "缓存上传未成功，将由 Colab 自行获取或编译"
fi

# 3. 直接同步本机 colab/bootstrap.sh 与 tool_sanitizer.py 到 Colab，并后台启动
BOOTSTRAP_B64=$(python3 -c "import base64, sys; print(base64.b64encode(open(sys.argv[1],'rb').read()).decode())" "$ROOT/colab/bootstrap.sh")
SANITIZER_B64=$(python3 -c "import base64, sys; print(base64.b64encode(open(sys.argv[1],'rb').read()).decode())" "$ROOT/colab/tool_sanitizer.py")
ENV_JSON=$(
    QUANT="${QUANT:-}" CTX="${CTX:-}" KV_TYPE="${KV_TYPE:-}" REASONING_BUDGET="${REASONING_BUDGET:-}" \
    ENABLE_MTP="${ENABLE_MTP:-0}" DISABLE_VISION="${DISABLE_VISION:-}" REPO="$REPO" RELEASE_TAG="$RELEASE_TAG" \
    MODEL_ALIAS="$MODEL_ALIAS" HF_TOKEN="${HF_TOKEN:-}" \
    python3 -c 'import json, os; keys=["QUANT","CTX","KV_TYPE","REASONING_BUDGET","ENABLE_MTP","DISABLE_VISION","REPO","RELEASE_TAG","MODEL_ALIAS","HF_TOKEN"]; print(json.dumps({k: os.environ[k] for k in keys if os.environ.get(k)}))'
)

launched=0
for _ in 1 2 3; do
    out=$(run_py <<EOF
import base64, json, os, subprocess

os.makedirs("/content/logs", exist_ok=True)
os.makedirs("/content/colab-qwen/colab", exist_ok=True)
for p in ("/content/logs/status", "/content/logs/dl.ok", "/content/logs/need_upload"):
    if os.path.exists(p):
        os.remove(p)

with open("/content/.qwen_key", "w") as f:
    f.write("$API_KEY")
os.chmod("/content/.qwen_key", 0o600)

with open("/content/colab-qwen/colab/bootstrap.sh", "wb") as f:
    f.write(base64.b64decode("$BOOTSTRAP_B64"))
os.chmod("/content/colab-qwen/colab/bootstrap.sh", 0o755)

with open("/content/colab-qwen/colab/tool_sanitizer.py", "wb") as f:
    f.write(base64.b64decode("$SANITIZER_B64"))

env = os.environ.copy()
env.update(json.loads('''$ENV_JSON'''))
subprocess.Popen(
    "exec setsid nohup bash /content/colab-qwen/colab/bootstrap.sh >/content/logs/bootstrap.log 2>&1 </dev/null",
    shell=True,
    env=env,
)
print("bootstrap 已在后台启动")
EOF
)
    echo "$out"
    if echo "$out" | grep -q "bootstrap 已在后台启动"; then
        launched=1
        break
    fi
    echo "启动 bootstrap 时连接抖动，5 秒后重试..."
    sleep 5
done
(( launched )) || { echo "无法启动 bootstrap.sh"; exit 1; }

# 4. 等待就绪
last=""
ready_status=""
empty_polls=0
while :; do
    st=$(run_py <<'EOF'
try: print(open("/content/logs/status").read().strip())
except FileNotFoundError: print("STARTING")
EOF
)
    st=$(echo "$st" | tail -1)
    if [[ -z "$st" ]]; then
        empty_polls=$((empty_polls + 1))
        if (( empty_polls >= 6 )); then
            "$COLAB" sessions 2>/dev/null | grep -qE "^\[$SESSION\] (gpu|tpu|cpu)-" \
                || { echo "Colab 会话 $SESSION 已失效，终止等待"; exit 1; }
            echo "[$(date +%T)] 状态轮询超时，继续重试..."
            empty_polls=0
        fi
        sleep 15
        continue
    fi
    empty_polls=0
    [[ "$st" != "$last" ]] && { echo "[$(date +%T)] $st"; last=$st; }
    case "$st" in
        READY*) ready_status="$st"; break ;;
        FAILED*)
            echo "--- Colab 错误日志末尾 ---"
            run_py <<'EOF'
import os
for name in ("bootstrap.log", "build.log", "dl.log", "server.log", "sanitizer.log"):
    p = f"/content/logs/{name}"
    if os.path.exists(p) and os.path.getsize(p) > 0:
        lines = open(p, errors="replace").read().splitlines()[-20:]
        print(f"=== {name} ===")
        print("\n".join(lines))
EOF
            exit 1
            ;;
    esac
    sleep 20
done

# 5. 若本次是首次编译，把产物缓存在本机（可选同步到自己的 GitHub Releases），下次开机直接复用
need=$(run_py <<'EOF'
import os
p = "/content/logs/need_upload"
print(open(p).read().strip() if os.path.exists(p) else "no")
EOF
)
sm=$(echo "$need" | tail -1 | tr -cd '0-9a-z')
if [[ -n "$sm" && "$sm" != "no" ]]; then
    local_target="$CACHE_DIR/llama-bin-sm${sm}.tar.gz"
    echo "下载编译好的 llama.cpp 到本机缓存 $local_target ..."
    if "$COLAB" download -s "$SESSION" /content/llama-bin.tar.gz "$local_target"; then
        echo "已缓存到本机：$local_target"
        if [[ -n "$REPO" ]] && command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
            echo "同步上传到 GitHub Releases ($REPO @ $RELEASE_TAG) ..."
            gh release view "$RELEASE_TAG" -R "$REPO" >/dev/null 2>&1 \
                || gh release create "$RELEASE_TAG" -R "$REPO" -t "llama.cpp CUDA 程序 (Qwen4)" \
                    -n "Colab 上编译的支持 Qwen4 的 llama-server，按显卡架构分文件（llama-bin-smXX.tar.gz）。"
            gh release upload "$RELEASE_TAG" -R "$REPO" "$local_target" --clobber
        fi
    fi
    run_py <<'EOF'
import os
if os.path.exists("/content/logs/need_upload"):
    os.remove("/content/logs/need_upload")
EOF
fi

# 6. 启动本地隧道（断线自动重连）并验证端口可用
"$HERE/tunnel.sh" start
healthy=0
for _ in $(seq 1 20); do
    if curl -fs -m 5 -o /dev/null "http://127.0.0.1:$LOCAL_PORT/v1/models" -H "Authorization: Bearer $API_KEY"; then
        healthy=1
        break
    fi
    sleep 3
done
if (( ! healthy )); then
    echo "警告：本地隧道 60 秒内未探测通 /v1/models，请检查日志：$CONF/tunnel.log"
fi

cat <<EOF

已就绪（$ready_status）。客户端填法：
  Base URL : http://127.0.0.1:$LOCAL_PORT/v1
  API Key  : $API_KEY
  模型名   : $MODEL_ALIAS
用完立即关机停扣费：$HERE/down.sh
EOF
