# colab-qwen (Qwen4-35B-A3B 适配版)

在 Google Colab GPU 上一键部署 [`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF)（基于最新版 `llama.cpp` 原生 `qwen4` 支持，含视觉权重与 PLE CPU 卸载），通过官方 Colab CLI 的 SSH 通道映射到本机，供 zcode 等 OpenAI 兼容客户端使用。

## 前提（本机一次性准备）

- `uv tool install google-colab-cli`，并登录一次：`colab sessions`
- （可选）若想把编译好的 `llama-server` 额外同步到自己的 GitHub Releases，再登录 `gh` 并传 `REPO=你的用户名/你的仓库`；默认已自动缓存在本机 `~/.config/colab-qwen/cache/qwen4/`

## 用法

```bash
mac/up.sh                          # 默认按 L4 → A100 依次尝试（最省计算单元）
mac/up.sh A100                     # 指定 A100
QUANT=UD-Q6_K_XL mac/up.sh A100    # 指定 A100 并覆盖为 UD-Q6_K_XL
ENABLE_MTP=1 mac/up.sh A100        # 开启内置 MTP 推测解码加速（推荐 A100）
DISABLE_VISION=1 mac/up.sh L4      # 禁用视觉权重，为 L4 腾出约 1 GiB 显存
mac/down.sh                        # 停隧道并释放运行时，立即停止扣计算单元
mac/tunnel.sh start|stop|status    # 只管本地隧道
```

`up.sh` 结束时会打印客户端填法：

- Base URL：`http://127.0.0.1:18089/v1`
- API Key：首次运行自动生成，存在 `~/.config/colab-qwen/key`
- 模型名：`Qwen4-35B-A3B-abliterated`

## 按显存自动选量化（双分片 + PLE 卸载到内存）

`Qwen4-35B-A3B` 每个档位拆分为 2 个分片：Shard 1（主干 + 35B MoE 专家）进显存，Shard 2（20.5B PLE 查表）通过 `-ot per_layer_token_embd=CPU` 驻留主机内存。

| 显存 | 默认量化档位 | Shard 1（显存） | Shard 2 PLE（内存） | 默认上下文 |
|---|---|---:|---:|---|
| ≥ 70GB（A100 80G / H100） | `UD-Q8_K_XL` | 37.75 GiB | 20.27 GiB (`Q8_0`) | 128K |
| ≥ 38GB（A100 40G） | `UD-Q5_K_XL` | 25.93 GiB | 14.31 GiB (`Q5_1`) | 128K |
| ≥ 22GB（L4 24G，主力推荐） | `UD-IQ4_XS` | 19.11 GiB | 10.73 GiB (`IQ4_NL`) | 64K |
| < 22GB（T4 16G 兜底） | `UD-IQ2_XS` | 12.06 GiB | 10.73 GiB (`IQ4_NL`) | 32K |

KV 缓存统一 `q8_0`，并启用 `--fit on`。可用环境变量 `QUANT`、`CTX`、`ENABLE_MTP`、`DISABLE_VISION` 覆盖。

## 流程与缓存机制

1. `colab new` 开 GPU 运行时（内置分配超时孤儿实例 `[?]` 自动清理）
2. 本机直接同步 `colab/bootstrap.sh` 与 `colab/tool_sanitizer.py` 到 Colab（无需先推 GitHub）
3. 首次遇到某种显卡架构（如 L4 `sm89`、A100 `sm80`）时，在 Colab 现场拉最新 `llama.cpp`（`>= b12971`）编译约 8 分钟，编译产物自动下载缓存到本机 `~/.config/colab-qwen/cache/qwen4/llama-bin-smXX.tar.gz`；下次再开同型号卡直接上传复用
4. 并行从 Hugging Face 下载双分片模型和 `mmproj-BF16.gguf`，启动 `llama-server`（8000）和 `tool_sanitizer.py`（8001）
5. 本机建 SSH 隧道 `127.0.0.1:18089 → 运行时 8001`，断线自动重连

## 网页版 Colab 兜底

若不用 `google-colab-cli`，可直接把 `colab/web_cell.py` 整段贴进 Colab 网页代码格运行（脚本自包含、无第三方公钥）。

## 注意

- 只要 Colab 运行时开着就会持续扣除计算单元，用完务必执行 `mac/down.sh`
- T4 标准实例内存仅约 12.7 GiB，加载 10.7 GiB 的 Shard 2 很吃紧，建议优先用 **L4** 或 **A100**
- 本仓库仅提供部署与隧道脚本，不包含任何模型权重；使用去拒答（abliterated / uncensored）模型时，请遵守上游模型许可协议、Google Colab 服务条款及当地法律法规，仅用于合规的安全评测与研究场景

## 开源来源与致谢

本项目依赖以下开源模型与工具（权属及许可归各上游项目所有）：

| 组件 | 上游来源 | 说明 |
|---|---|---|
| 去拒答量化模型 | [`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) | 社区发布的 abliterated（tensor-transplant 去拒答）UD-GGUF 分片及 `mmproj-BF16.gguf` 视觉权重 |
| 基座模型 | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 阿里 Qwen 团队开源的 35B MoE（3B 激活参数）多模态长上下文模型 |
| 动态量化格式参考 | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | Unsloth Dynamic (UD) 双分片量化结构参考 |
| 推理引擎 | [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) | 原生 `qwen4` 与 PLE 卸载支持（默认拉取官方 `b13056` CUDA 12.8 预编译包，不兼容时回退源码编译） |
| Colab 命令行工具 | [`googlecolab/google-colab-cli`](https://github.com/googlecolab/google-colab-cli) | 官方 Colab CLI，负责运行时创建、脚本同步与 SSH 代理通道 |
| 模型下载工具 | [`huggingface/huggingface_hub`](https://github.com/huggingface/huggingface_hub) | 通过 `hf download` / `hf_xet` 下载模型权重 |
| 网页版临时隧道 | [`cloudflare/cloudflared`](https://github.com/cloudflare/cloudflared) | `colab/web_cell.py` 兜底方案使用的 Cloudflare Tunnel |
| 前置兼容代理 | [`encode/uvicorn`](https://github.com/encode/uvicorn)、[`encode/httpx`](https://github.com/encode/httpx) | `colab/tool_sanitizer.py` 运行依赖 |
