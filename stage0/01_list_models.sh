#!/usr/bin/env bash
# ============================================================
# 阶段 0 - 练习 1：列出可用模型
# 学到什么：
#   - /v1/models 接口的作用
#   - NewAPI 网关暴露了哪些模型
#   - 确认链路通畅（鉴权 + 网络）
# ============================================================
set -euo pipefail

# 从 .env 加载配置
if [[ -f ../.env ]]; then
  source ../.env
elif [[ -f .env ]]; then
  source .env
else
  echo "❌ 找不到 .env 文件" >&2; exit 1
fi

echo "🔍 请求: ${OPENAI_API_BASE}/models"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

curl -s "${OPENAI_API_BASE}/models" \
  -H "Authorization: Bearer ${OPENAI_API_KEY}" | jq .

echo ""
echo "✅ 如果上面输出了模型列表，说明链路通畅。"
echo "💡 把你喜欢的模型名记下来，更新 .env 里的 DEFAULT_MODEL"