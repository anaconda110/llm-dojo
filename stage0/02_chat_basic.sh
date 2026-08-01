#!/usr/bin/env bash
# ============================================================
# 阶段 0 - 练习 2：基础对话（非流式）
# 学到什么：
#   - /v1/chat/completions 的请求体格式
#   - messages 数组、role（system/user/assistant）
#   - 非流式返回的完整 JSON 结构
# ============================================================
set -euo pipefail

if [[ -f ../.env ]]; then source ../.env; elif [[ -f .env ]]; then source .env; else echo "❌ 找不到 .env" >&2; exit 1; fi

MODEL="${DEFAULT_MODEL:-qwen3.5:397b}"

echo "🤖 模型: ${MODEL}"
echo "📝 问题: 用一句话解释什么是 API 网关"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

curl -s "${OPENAI_API_BASE}/chat/completions" \
  -H "Authorization: Bearer ${OPENAI_API_KEY}" \
  -H "Content-Type: application/json" \
  -d "$(cat <<EOF
{
  "model": "${MODEL}",
  "messages": [
    {"role": "system", "content": "你是一个技术讲师，用简洁通俗的中文回答。"},
    {"role": "user", "content": "用一句话解释什么是 API 网关"}
  ],
  "temperature": 0.7,
  "max_tokens": 200
}
EOF
)" | jq .

echo ""
echo "💡 观察 response.choices[0].message.content 就是模型的回答"
echo "💡 usage 字段显示了 prompt_tokens / completion_tokens / total_tokens"