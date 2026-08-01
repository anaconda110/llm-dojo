#!/usr/bin/env bash
# ============================================================
# 阶段 0 - 练习 3：流式对话（SSE）
# 学到什么：
#   - stream: true 的作用
#   - SSE（Server-Sent Events）的原始格式：data: {...}\n\n
#   - 每个 chunk 里的 choices[0].delta.content
#   - 流式结束标志：data: [DONE]
# ============================================================
set -euo pipefail

if [[ -f ../.env ]]; then source ../.env; elif [[ -f .env ]]; then source .env; else echo "❌ 找不到 .env" >&2; exit 1; fi

MODEL="${DEFAULT_MODEL:-qwen3.5:397b}"

echo "🤖 模型: ${MODEL}"
echo "📝 流式输出: 用三句话介绍 Docker 的核心概念"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

curl -sN "${OPENAI_API_BASE}/chat/completions" \
  -H "Authorization: Bearer ${OPENAI_API_KEY}" \
  -H "Content-Type: application/json" \
  -d "$(cat <<EOF
{
  "model": "${MODEL}",
  "messages": [
    {"role": "user", "content": "用三句话介绍 Docker 的核心概念"}
  ],
  "stream": true,
  "max_tokens": 300
}
EOF
)"

echo ""
echo ""
echo "💡 注意上面的输出不是一整块 JSON，而是很多行 data: {...}"
echo "💡 最后一行是 data: [DONE]，表示流结束"
echo "💡 每个 chunk 只包含一小段文本（delta），客户端需要拼接"