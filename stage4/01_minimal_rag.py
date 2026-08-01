#!/usr/bin/env python3
# ============================================================
# 阶段 4 - 练习 1：手写极简 RAG（不依赖任何框架）
# 学到什么：
#   - RAG 的核心：检索 + 生成
#   - 文档切分（chunking）
#   - Embedding API 调用
#   - 余弦相似度计算（纯 numpy，不用向量库）
#   - 上下文组装 + LLM 生成
#
# 这是理解 RAG 原理最重要的一步——先手写，再用框架
# ============================================================
import os
import sys
import json
import math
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
    print("❌ 请在 .env 中配置")
    sys.exit(1)

console = Console()

# ── 知识库文档 ──
DOCUMENTS = [
    "Python 是一种高级编程语言，由 Guido van Rossum 于 1991 年创建。它以代码可读性和简洁语法著称，广泛用于 Web 开发、数据科学、人工智能和自动化脚本。",
    "Docker 是一个容器化平台，它将应用及其依赖打包到容器中，确保在任何环境中一致运行。Docker 使用 Linux 内核的 cgroups 和 namespaces 实现隔离。",
    "RAG（检索增强生成）是一种结合检索和生成的技术。它先从知识库中检索相关文档，然后将检索结果作为上下文输入给大模型，让模型基于事实回答问题。",
    "向量数据库是专为存储和检索高维向量设计的系统。常见的向量数据库包括 Chroma、Qdrant、Pinecone 和 Weaviate。它们使用近似最近邻（ANN）算法加速搜索。",
    "Transformer 是 2017 年 Google 提出的神经网络架构，使用自注意力机制处理序列数据。它是 GPT、BERT 等现代大语言模型的基础架构。",
    "Function Calling 是大模型的一种能力，它可以根据用户意图判断需要调用哪个外部工具（函数），然后生成结构化的调用参数，由客户端执行后将结果返回给模型。",
    "Kubernetes（K8s）是一个容器编排系统，用于自动部署、扩展和管理容器化应用。它提供了服务发现、负载均衡、存储编排和自动扩缩容等功能。",
    "Embedding 是将文本转换为高维向量的过程，使得语义相近的文本在向量空间中距离也相近。它是语义搜索和 RAG 系统的核心基础。",
]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """计算两个向量的余弦相似度（纯数学，不用库）"""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


async def get_embedding(client: AsyncOpenAI, text: str) -> list[float]:
    """调用 embedding API 获取文本向量"""
    resp = await client.embeddings.create(
        model="text-embedding-norm",
        input=text,
    )
    return resp.data[0].embedding


async def build_index(client: AsyncOpenAI) -> list[dict]:
    """为知识库文档建立向量索引"""
    console.print("[bold]🏗 构建向量索引...[/]")
    index = []
    for i, doc in enumerate(DOCUMENTS):
        emb = await get_embedding(client, doc)
        index.append({"id": i, "text": doc, "embedding": emb})
        console.print(f"  ✅ 文档 {i}: {len(emb)} 维 | {doc[:40]}...")
    return index


async def retrieve(index: list[dict], query_emb: list[float], top_k: int = 3) -> list[dict]:
    """检索最相关的 top_k 个文档"""
    scored = []
    for item in index:
        score = cosine_similarity(query_emb, item["embedding"])
        scored.append({**item, "score": score})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


async def generate(client: AsyncOpenAI, query: str, retrieved: list[dict]) -> str:
    """基于检索结果生成回答"""
    context = "\n\n".join(f"[文档{i+1}] {r['text']}" for i, r in enumerate(retrieved))
    prompt = f"""请根据以下参考资料回答问题。如果资料中没有答案，请明确说明"资料中未找到相关信息"。

参考资料：
{context}

问题：{query}

回答："""
    response = await client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=300,
    )
    return response.choices[0].message.content.strip()


async def main():
    client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)

    console.print("=" * 60, style="bold cyan")
    console.print("🤖 手写极简 RAG（无框架）", style="bold cyan")
    console.print("=" * 60, style="bold cyan")
    console.print(f"📚 知识库: {len(DOCUMENTS)} 篇文档\n")

    # 1. 构建索引
    index = await build_index(client)

    # 2. 测试问答
    questions = [
        "RAG 是什么？",
        "谁创建了 Python？",
        "Transformer 和 GPT 有什么关系？",
        "Kubernetes 能做什么？",  # 这个在知识库中没有
    ]

    for q in questions:
        console.print(f"\n{'─' * 60}")
        console.print(f"❓ 问题: {q}")

        # 获取查询向量
        query_emb = await get_embedding(client, q)

        # 检索
        results = await retrieve(index, query_emb, top_k=3)
        console.print("🔍 检索结果:")
        for i, r in enumerate(results, 1):
            console.print(f"  {i}. [dim]score={r['score']:.4f}[/] {r['text'][:50]}...")

        # 生成
        answer = await generate(client, q, results)
        console.print(f"🤖 回答: {answer}")

    console.print(f"\n{'━' * 60}")
    console.print("💡 RAG = Embedding（向量化）→ 检索（余弦相似度）→ 生成（LLM）")
    console.print("💡 手写版让你看清每一步，后续框架版会封装这些步骤")
    console.print("💡 生产环境用向量数据库代替纯内存计算（ANN 算法加速）")


if __name__ == "__main__":
    asyncio.run(main())
