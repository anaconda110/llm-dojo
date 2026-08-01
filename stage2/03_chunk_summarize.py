#!/usr/bin/env python3
# ============================================================
# 阶段 2 - 练习 3：长文档分块摘要（Map-Reduce 模式）
# 学到什么：
#   - 长文本为什么不能直接塞进 context（token 限制 + 成本）
#   - 文本分块策略：按字符数切分 + 重叠保留上下文
#   - Map-Reduce 模式：先对每块摘要（map），再对摘要汇总（reduce）
#   - 成本估算：分块调用的总 token 消耗
# ============================================================
import os
import sys
import asyncio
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


# ── 模拟一篇长文档 ──
LONG_TEXT = """
# 人工智能发展简史

## 早期探索（1950s-1970s）

人工智能的概念最早可以追溯到1950年，图灵提出了著名的图灵测试，用来判断机器是否具有智能。
1956年的达特茅斯会议标志着人工智能作为一门学科的正式诞生，麦卡锡、明斯基等学者首次提出"人工智能"这一术语。

在这个阶段，研究者们对AI充满了乐观情绪。他们认为只要几十年就能创造出与人类智能相当的机器。
早期的成就包括：能证明数学定理的程序、能下跳棋的程序、以及最早的聊天机器人ELIZA。

然而到了1970年代，AI研究遭遇了第一次寒冬。人们发现早期的算法在处理复杂问题时力不从心，
计算能力不足，数据匮乏。政府和企业大幅削减了AI研究的资金投入。

## 专家系统时代（1980s-1990s）

1980年代，专家系统成为AI的主流。专家系统通过编码人类专家的知识规则来解决特定领域的问题。
典型的应用包括医疗诊断、化学分析、矿产勘探等。MYCIN系统就是一个著名的医学诊断专家系统。

这个时期，日本提出了"第五代计算机"计划，投入大量资源研发智能计算机。
其他国家也纷纷跟进，掀起了AI研究的第二波热潮。

然而专家系统存在明显的局限性：知识获取困难、规则难以维护、无法处理不确定性。
到了1990年代后期，专家系统的维护成本远超收益，AI再次进入寒冬。

## 机器学习时代（2000s-2010s）

2000年代开始，随着互联网的发展和数据的大量积累，机器学习逐渐成为AI的主流方法。
与专家系统不同，机器学习让计算机从数据中自动学习模式，而不需要人工编写规则。

2006年，Hinton提出了深度学习的概念，使用多层神经网络来学习数据的层次表示。
2012年，AlexNet在ImageNet竞赛中大幅领先，标志着深度学习革命的开始。

这个时期的关键技术包括：卷积神经网络（CNN）用于图像识别、
循环神经网络（RNN）用于序列数据、以及各种优化算法的改进。

## 大模型时代（2020s-至今）

2017年，Google发表了Transformer论文，提出了"注意力机制"，彻底改变了自然语言处理领域。
Transformer架构成为了后来所有大语言模型的基础。

2020年，OpenAI发布了GPT-3，拥有1750亿参数，展示了惊人的少样本学习能力。
2022年，ChatGPT发布，引发了全球对AI的广泛关注。

2023-2024年，GPT-4、Claude、Gemini、Llama等模型相继发布，
大模型的能力从文本扩展到图像、音频、视频的多模态理解。

当前，AI的发展面临几个关键挑战：模型的可靠性（幻觉问题）、
安全性（有害内容生成）、成本（推理费用高昂）、以及对就业市场的影响。
"""


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    将长文本按字符数分块，保留重叠部分防止上下文断裂。
    
    chunk_size: 每块的目标长度
    overlap: 相邻块的重叠长度（确保边界信息不丢失）
    """
    text = text.strip()
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        # 下一块的起点 = 当前终点 - 重叠
        start = end - overlap
        if start >= len(text):
            break
    return chunks


async def summarize_chunk(client: AsyncOpenAI, chunk: str) -> str:
    """Map 阶段：对单个 chunk 做摘要"""
    response = await client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "你是摘要助手。用 2-3 句话总结下面这段文字的要点。"},
            {"role": "user", "content": chunk},
        ],
        temperature=0,
        max_tokens=150,
    )
    return response.choices[0].message.content.strip()


async def summarize_all(client: AsyncOpenAI, summaries: list[str]) -> str:
    """Reduce 阶段：把所有分块摘要汇总成最终摘要"""
    combined = "\n\n".join(f"[片段{i+1}] {s}" for i, s in enumerate(summaries))
    response = await client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "你是摘要助手。下面是一篇长文档的分块摘要，请汇总成一份完整的全文摘要（200字以内）。"},
            {"role": "user", "content": combined},
        ],
        temperature=0,
        max_tokens=300,
    )
    return response.choices[0].message.content.strip()


async def main():
    client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)

    console.print("=" * 60, style="bold cyan")
    console.print("🤖 长文档分块摘要  |  Map-Reduce 模式", style="bold cyan")
    console.print("=" * 60, style="bold cyan")

    text_len = len(LONG_TEXT.strip())
    console.print(f"📄 原文长度: {text_len} 字符")

    # ── 分块 ──
    chunk_size = 500
    overlap = 50
    chunks = chunk_text(LONG_TEXT, chunk_size=chunk_size, overlap=overlap)
    console.print(f"🔪 分块: {len(chunks)} 块  (chunk_size={chunk_size}, overlap={overlap})\n")

    for i, chunk in enumerate(chunks, 1):
        console.print(f"  [dim]块 {i}: {len(chunk)} 字符 | {chunk[:60]}...[/]")

    # ── Map: 并发摘要每块 ──
    console.print(f"\n[bold green]━ Map 阶段：并发摘要 {len(chunks)} 个分块 ━[/]")
    semaphore = asyncio.Semaphore(3)
    async def map_one(i, chunk):
        async with semaphore:
            summary = await summarize_chunk(client, chunk)
            console.print(f"  ✅ 块 {i+1} 摘要完成: {summary[:50]}...")
            return summary

    chunk_summaries = await asyncio.gather(*[map_one(i, c) for i, c in enumerate(chunks)])

    # ── Reduce: 汇总 ──
    console.print(f"\n[bold blue]━ Reduce 阶段：汇总所有摘要 ━[/]")
    final_summary = await summarize_all(client, chunk_summaries)
    console.print(f"📝 最终摘要:\n{final_summary}")

    console.print(f"\n{'━' * 60}")
    console.print("💡 Map-Reduce 模式：先分块摘要（map），再汇总（reduce）")
    console.print("💡 overlap 防止分块边界丢失上下文信息")
    console.print("💡 并发执行 map 阶段可以大幅加速")
    console.print("💡 成本 = N 次 chunk 调用 + 1 次 reduce 调用")


if __name__ == "__main__":
    asyncio.run(main())