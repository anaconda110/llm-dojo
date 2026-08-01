#!/usr/bin/env python3
# ============================================================
# 阶段 2 - 练习 2：重试与错误处理（tenacity）
# 学到什么：
#   - API 调用中常见的错误类型（429 限流 / 500 服务器错误 / 超时）
#   - tenacity 库：指数退避重试策略
#   - 区分可重试错误（临时性）和不可重试错误（永久性）
#   - 重试对成本的影响：失败重试也会消耗 token
# ============================================================
import os
import sys
import asyncio
import random
from dotenv import load_dotenv
from openai import AsyncOpenAI, RateLimitError, APIConnectionError, APITimeoutError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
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


# ── 模拟一个不稳定的调用 ──
class UnstableAPI:
    """模拟一个 30% 概率失败的不稳定 API"""
    def __init__(self, real_client):
        self.client = real_client
        self.call_count = 0

    async def call(self, prompt):
        self.call_count += 1
        # 模拟随机失败
        if random.random() < 0.3:
            raise APIConnectionError(request=None, message="模拟网络波动")
        response = await self.client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=50,
        )
        return response.choices[0].message.content.strip()


# ── 用 tenacity 包装重试逻辑 ──
@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type((APIConnectionError, APITimeoutError, RateLimitError)),
    reraise=True,
)
async def call_with_retry(api, prompt):
    """带指数退避重试的 API 调用"""
    return await api.call(prompt)


async def main():
    client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)
    api = UnstableAPI(client)

    console.print("=" * 60, style="bold cyan")
    console.print("🤖 重试与错误处理 Demo  |  tenacity", style="bold cyan")
    console.print("=" * 60, style="bold cyan")
    console.print("📝 用不稳定 API（30% 随机失败）测试重试策略\n")

    prompts = [
        "1+1等于几？",
        "水的化学式是什么？",
        "地球绕太阳一圈要多久？",
        "光速是多少？",
        "中国的首都是哪里？",
    ]

    results = []
    for i, prompt in enumerate(prompts, 1):
        console.print(f"\n[bold]📝 任务 {i}: {prompt}[/]")
        try:
            result = await call_with_retry(api, prompt)
            console.print(f"  ✅ 结果: {result}")
            console.print(f"  📊 实际调用次数: {api.call_count}")
            results.append(result)
        except Exception as e:
            console.print(f"  ❌ 最终失败: {e}")
            results.append(None)
        api.call_count = 0

    console.print(f"\n{'━' * 60}")
    success = sum(1 for r in results if r)
    console.print(f"📊 成功率: {success}/{len(prompts)}")
    console.print()
    console.print("💡 tenacity 的指数退避：每次失败后等待时间翻倍（1s→2s→4s→8s→10s）")
    console.print("💡 只重试临时性错误（网络/超时/限流），不重试永久性错误（如 401 鉴权失败）")
    console.print("💡 生产环境建议：重试次数 ≤ 5，最大等待 ≤ 30s，避免雪崩")


if __name__ == "__main__":
    asyncio.run(main())
