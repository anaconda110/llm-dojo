#!/usr/bin/env python3
# ============================================================
# 阶段 1 - 练习 4：Prompt 压缩与 Token 成本实验
# 学到什么：
#   - tiktoken 估算 token 数量
#   - 啰嗦 prompt vs 精简 prompt 的 token 消耗对比
#   - 同一任务不同 prompt 的效果差异
#   - 成本意识：省 token = 省钱 = 省额度
# ============================================================
import os
import sys
from dotenv import load_dotenv
from openai import OpenAI

# tiktoken 不一定能精确匹配所有模型的分词器，但用于估算足够
try:
    import tiktoken
except ImportError:
    print("❌ 请先安装 tiktoken: pip install tiktoken")
    sys.exit(1)

env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(env_path)

BASE_URL = os.getenv("OPENAI_API_BASE")
API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("DEFAULT_MODEL", "qwen3.5:397b")

if not BASE_URL or not API_KEY:
    print("❌ 请在 .env 中配置 OPENAI_API_BASE 和 OPENAI_API_KEY")
    sys.exit(1)

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

# tiktoken 的编码器（cl100k_base 是 GPT-4/通用模型的近似分词器）
try:
    enc = tiktoken.get_encoding("cl100k_base")
except Exception:
    enc = tiktoken.get_encoding("gpt2")  # fallback


def count_tokens(text: str) -> int:
    """估算文本的 token 数量"""
    return len(enc.encode(text))


# ── 同一个任务，两种 prompt ──
TASK = "解释什么是 Docker 容器"

# 版本 A：啰嗦 prompt
PROMPT_A = """你是一个非常专业和资深的技术专家，拥有多年的软件开发和运维经验。
现在请你用你的专业知识，详细地、全面地解释一下什么是 Docker 容器。
请从以下几个方面来阐述：
1. Docker 容器的历史背景和发展
2. Docker 容器的技术原理
3. Docker 容器与虚拟机的区别
4. Docker 容器的应用场景
请用通俗易懂的语言，让初学者也能理解。
回答字数在 200 字左右。"""

# 版本 B：精简 prompt（同样的意图，更少的 token）
PROMPT_B = "用 200 字解释 Docker 容器，面向初学者。"


def run_experiment(label: str, prompt: str):
    tokens_in = count_tokens(prompt)
    print(f"\n{'─' * 60}")
    print(f"📋 {label}")
    print(f"   Prompt token 数: {tokens_in}")
    print(f"   Prompt 内容: {prompt[:80]}...")

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=300,
        )
        reply = response.choices[0].message.content
        tokens_out = count_tokens(reply)
        usage = response.usage

        print(f"   回答 token 数: {tokens_out}")
        if usage:
            print(f"   API 报告: prompt={usage.prompt_tokens} "
                  f"completion={usage.completion_tokens} "
                  f"total={usage.total_tokens}")
        print(f"   回答预览: {reply[:150]}...")
        return tokens_in, (usage.completion_tokens if usage else tokens_out)

    except Exception as e:
        print(f"   ❌ 调用失败: {e}")
        return tokens_in, 0


print("=" * 60)
print(f"🤖 Prompt 压缩实验  |  模型: {MODEL}")
print("=" * 60)
print(f"📝 任务: {TASK}")
print(f"📏 tiktoken 编码器: {enc.name}")

in_a, out_a = run_experiment("版本 A（啰嗦）", PROMPT_A)
in_b, out_b = run_experiment("版本 B（精简）", PROMPT_B)

print(f"\n{'━' * 60}")
print("📊 成本对比:")
print(f"   版本 A 总 token: {in_a + out_a}  (prompt={in_a} + completion={out_a})")
print(f"   版本 B 总 token: {in_b + out_b}  (prompt={in_b} + completion={out_b})")
if in_a > 0:
    ratio = (1 - (in_b + out_b) / (in_a + out_a)) * 100
    print(f"   版本 B 节省了 {ratio:.0f}% 的 token 消耗")
print()
print("💡 在批处理场景下，prompt 压缩能显著降低成本")
print("💡 但要注意：过度压缩可能丢失关键指令，导致输出质量下降")
print("💡 最佳实践：保持指令清晰，去掉客套话和重复约束")