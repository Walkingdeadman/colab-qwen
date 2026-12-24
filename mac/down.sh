#!/bin/bash
# 一键关机：停隧道，释放 Colab 运行时（立即停止扣计算单元）。
set -uo pipefail

COLAB=${COLAB:-$(command -v colab 2>/dev/null || echo "$HOME/.local/bin/colab")}
SESSION=${SESSION:-colab}
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

"$HERE/tunnel.sh" stop
"$COLAB" stop -s "$SESSION"
"$COLAB" usage | tail -5
