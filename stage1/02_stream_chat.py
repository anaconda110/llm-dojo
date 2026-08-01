#!/usr/bin/env python3
# ============================================================
# 阶段 1 - 练习 2：流式打字机效果
# 学到什么：
#   - stream=True 参数
#   - 逐 chunk 处理：response.choices[0].delta.content
#   - 模拟 ChatGPT 的逐字显示体验
#   - 流式调用的 token 统计（部分 API 在最后一个 chunk 返回 usage）
# ============================================================
import os
import sys
from dotenv import load_dotenv
from openai import OpenAI

env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(env_path)

BASE_URL = os.getenv("OPENAI_API_BASE")
API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("DEFAULT_MODEL", "qwen3.5:397b")

if not BASE_URL or not API_KEY:
    print("❌ 请在 .env 中配置 OPENAI_API_BASE 和 OPENAI_API_KEY")
    sys.exit(1)

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

QUESTIONS = [
    "用 100 字解释什么是向量数据库",
    "写一个 Python 的 hello world 并说明每一行的作用",
    "对比 RAG 和 fine-tuning 的优缺点",
]

print("=" * 60)
print(f"🤖 流式打字机 Demo  |  模型: {MODEL}")
print("=" * 60)

for i, q in enumerate(QUESTIONS, 1):
    print(f"\n{'─' * 60}")
    print(f"📝 问题 {i}: {q}")
    print(f"🤖 回答: ", end="", flush=True)

    full_text = ""
    try:
        stream = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "你是一个技术讲师，用简洁的中文回答。"},
                {"role": "user", "content": q},
            ],
            stream=True,          # 关键：开启流式
            temperature=0.7,
            max_tokens=300,
        )

        # 逐 chunk 读取并实时打印
        for chunk in stream:
            # 流的最后一个 chunk 可能 choices 为空（只携带 usage 统计）
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta and delta.content:
                print(delta.content, end="", flush=True)  # 不换行，立即输出
                full_text += delta.content

        print()  # 回答结束换行

    except Exception as e:
        print(f"\n❌ 调用失败: {e}")

print(f"\n{'─' * 60}")
print("💡 stream=True 时，response 是一个迭代器，每个 chunk 只含一小段文本")
print("💡 flush=True 让 print 立即输出到终端，不等待缓冲区填满")