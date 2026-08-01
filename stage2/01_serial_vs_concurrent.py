#!/usr/bin/env python3
# ============================================================
# 阶段 2 - 练习 1：串行 vs 并发调用对比
# 学到什么：
#   - 串行调用的性能瓶颈（一个接一个，总时间 = N × 单次延迟）
#   - 并发调用（asyncio + AsyncOpenAI）大幅缩短总时间
#   - 速率限制（rate limiting）：用 Semaphore 控制并发数避免被网关拒绝
#   - 性能对比与加速比计算
# ============================================================
import os
import sys
import asyncio
import time
from dotenv import load_dotenv
from openai import AsyncOpenAI
from rich.console import Console

env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(env_path)

BASE_URL = os.getenv("OPENAI_API_BASE")
API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("DEFAULT_MODEL", "qwen3.5:397b")

if not BASE_URL or not API_KEY:
    print("❌ 请在 .env 中配置 OPENAI_API_BASE 和 OPENAI_API_KEY")
    sys.exit(1)

console = Console()

# 测试任务：翻译 10 个短句
SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "Artificial intelligence is transforming every industry.",
    "A journey of a thousand miles begins with a single step.",
    "To be or not to be, that is the question.",
    "The best way to predict the future is to invent it.",
    "Knowledge is power, but wisdom is knowing how to use it.",
    "The only thing we have to fear is fear itself.",
    "In the middle of difficulty lies opportunity.",
    "Life is what happens when you're busy making other plans.",
    "The greatest glory is not in never falling, but in rising every time we fall.",
]


async def translate_serial(client, sentences):
    """串行调用：一个接一个，总时间 ≈ N × 单次延迟"""
    results = []
    for sentence in sentences:
        response = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "你是翻译助手，将英文翻译成简洁的中文。只输出翻译结果。"},
                {"role": "user", "content": sentence},
            ],
            temperature=0,
            max_tokens=100,
        )
        results.append(response.choices[0].message.content.strip())
    return results


async def translate_concurrent(client, sentences, max_concurrent=5):
    """并发调用：用 Semaphore 控制最大并发数，避免被限流"""
    semaphore = asyncio.Semaphore(max_concurrent)

    async def translate_one(sentence):
        async with semaphore:
            response = await client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": "你是翻译助手，将英文翻译成简洁的中文。只输出翻译结果。"},
                    {"role": "user", "content": sentence},
                ],
                temperature=0,
                max_tokens=100,
            )
            return response.choices[0].message.content.strip()

    return await asyncio.gather(*[translate_one(s) for s in sentences])


async def main():
    client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)

    console.print("=" * 60, style="bold cyan")
    console.print(f"🤖 串行 vs 并发对比  |  模型: {MODEL}", style="bold cyan")
    console.print("=" * 60, style="bold cyan")
    console.print(f"📝 翻译 {len(SENTENCES)} 个句子\n")

    # ── 串行 ──
    console.print("[yellow]━ 串行调用（一个接一个）━[/]")
    start = time.time()
    results_serial = await translate_serial(client, SENTENCES)
    serial_time = time.time() - start
    console.print(f"  ⏱ 耗时: {serial_time:.1f}s  |  平均: {serial_time/len(SENTENCES):.1f}s/条\n")

    # ── 并发 ──
    console.print("[green]━ 并发调用（max_concurrent=5）━[/]")
    start = time.time()
    results_concurrent = await translate_concurrent(client, SENTENCES, max_concurrent=5)
    concurrent_time = time.time() - start
    console.print(f"  ⏱ 耗时: {concurrent_time:.1f}s  |  平均: {concurrent_time/len(SENTENCES):.1f}s/条\n")

    # ── 对比 ──
    speedup = serial_time / concurrent_time if concurrent_time > 0 else 0
    console.print("━" * 60, style="bold")
    console.print("📊 性能对比:", style="bold")
    console.print(f"  串行:   {serial_time:.1f}s")
    console.print(f"  并发:   {concurrent_time:.1f}s")
    console.print(f"  加速比: {speedup:.1f}x")
    console.print()

    # 展示翻译结果
    console.print("━ 翻译结果 ━", style="bold")
    for i, (en, zh) in enumerate(zip(SENTENCES, results_concurrent), 1):
        console.print(f"  {i}. [dim]{en[:50]}...[/]")
        console.print(f"     → {zh}")

    console.print(f"\n💡 并发调用用 asyncio.gather + Semaphore 控制最大并发数")
    console.print(f"💡 注意：并发数不是越大越好，太高会被网关限流（429 错误）")


if __name__ == "__main__":
    asyncio.run(main())
