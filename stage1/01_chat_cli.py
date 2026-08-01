#!/usr/bin/env python3
# ============================================================
# 阶段 1 - 练习 1：多轮对话 CLI
# 学到什么：
#   - openai SDK 初始化（base_url + api_key）
#   - 多轮对话的 messages 数组管理
#   - System Prompt 设定角色
#   - 交互式 REPL 循环
# ============================================================
import os
import sys
from dotenv import load_dotenv
from openai import OpenAI

# 找到项目根目录的 .env
env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(env_path)

BASE_URL = os.getenv("OPENAI_API_BASE")
API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("DEFAULT_MODEL", "qwen3.5:397b")

if not BASE_URL or not API_KEY:
    print("❌ 请在 .env 中配置 OPENAI_API_BASE 和 OPENAI_API_KEY")
    sys.exit(1)

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

# 对话历史——多轮对话的核心：客户端负责维护 messages 数组
SYSTEM_PROMPT = "你是一个耐心友好的技术导师，用简洁通俗的中文回答问题，适当举例子。"
messages = [{"role": "system", "content": SYSTEM_PROMPT}]

print("=" * 60)
print(f"🤖 多轮对话 CLI  |  模型: {MODEL}")
print("=" * 60)
print("💡 输入问题开始对话。命令：")
print("   /clear  清空对话历史")
print("   /quit   退出")
print("=" * 60)

while True:
    try:
        user_input = input("\n🧑 你: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n👋 再见！")
        break

    if not user_input:
        continue
    if user_input == "/quit":
        print("👋 再见！")
        break
    if user_input == "/clear":
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        print("🔄 对话历史已清空")
        continue

    # 把用户输入加入历史
    messages.append({"role": "user", "content": user_input})

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.7,
        )
        reply = response.choices[0].message.content
        print(f"\n🤖 AI: {reply}")

        # 把模型的回复也加入历史，这样下一轮才有上下文
        messages.append({"role": "assistant", "content": reply})

        # 显示 token 消耗——培养成本意识
        usage = response.usage
        if usage:
            print(f"📊 tokens: prompt={usage.prompt_tokens} "
                  f"completion={usage.completion_tokens} "
                  f"total={usage.total_tokens}")

    except Exception as e:
        print(f"❌ 调用失败: {e}")
        # 失败时把刚才的用户消息移除，避免历史污染
        messages.pop()