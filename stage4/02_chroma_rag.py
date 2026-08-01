#!/usr/bin/env python3
# ============================================================
# 阶段 4 - 练习 2：用 Chroma 向量数据库的 RAG
# 学到什么：
#   - 向量数据库（Chroma）的基本操作：创建集合、插入、查询
#   - 与手写版的对比：框架帮你封装了什么
#   - 元数据过滤：按标签缩小检索范围
#   - 持久化：数据存到磁盘，重启不丢失
#
# 安装：pip install chromadb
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
    print("❌ 请在 .env 中配置")
    sys.exit(1)

console = Console()

DOCUMENTS = [
    {"text": "Python 是一种高级编程语言，由 Guido van Rossum 于 1991 年创建。", "category": "编程"},
    {"text": "Docker 是一个容器化平台，将应用及依赖打包到容器中。", "category": "运维"},
    {"text": "RAG 结合检索和生成，先检索相关文档再让模型基于事实回答。", "category": "AI"},
    {"text": "向量数据库存储高维向量，用 ANN 算法加速相似度搜索。", "category": "AI"},
    {"text": "Transformer 使用自注意力机制，是 GPT/BERT 的基础架构。", "category": "AI"},
    {"text": "Kubernetes 是容器编排系统，用于自动部署和管理容器应用。", "category": "运维"},
]


async def get_embedding(client, text):
    resp = await client.embeddings.create(model="text-embedding-norm", input=text)
    return resp.data[0].embedding


async def main():
    # 延迟导入，避免没装 chromadb 时其他脚本也报错
    try:
        import chromadb
    except ImportError:
        console.print("[red]❌ 请先安装: pip install chromadb[/]")
        return

    client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)

    console.print("=" * 60, style="bold cyan")
    console.print("🤖 Chroma 向量数据库 RAG", style="bold cyan")
    console.print("=" * 60, style="bold cyan")

    # 1. 初始化 Chroma（持久化到本地目录）
    db_path = os.path.join(os.path.dirname(__file__), "chroma_db")
    chroma_client = chromadb.PersistentClient(path=db_path)

    # 创建集合（类似数据库的表）
    collection = chroma_client.get_or_create_collection(
        name="knowledge_base",
        metadata={"description": "Code Dojo 知识库"}
    )
    console.print(f"📂 集合: {collection.name}")

    # 2. 插入文档（如果已有数据则跳过）
    if collection.count() == 0:
        console.print("\n[bold]🏗 插入文档...[/]")
        for i, doc in enumerate(DOCUMENTS):
            emb = await get_embedding(client, doc["text"])
            collection.add(
                ids=[f"doc_{i}"],
                documents=[doc["text"]],
                embeddings=[emb],
                metadatas=[{"category": doc["category"]}],
            )
            console.print(f"  ✅ doc_{i} [{doc['category']}] {doc['text'][:30]}...")
    else:
        console.print(f"\n  已有 {collection.count()} 条数据，跳过插入")

    # 3. 检索 + 生成
    questions = [
        ("RAG 是什么？", None),
        ("容器编排工具有哪些？", None),
        ("编程语言有哪些？", {"category": "编程"}),  # 带元数据过滤
    ]

    for q, filter_meta in questions:
        console.print(f"\n{'─' * 60}")
        console.print(f"❓ 问题: {q}")
        if filter_meta:
            console.print(f"   [dim]过滤: {filter_meta}[/]")

        query_emb = await get_embedding(client, q)

        # Chroma 查询
        results = collection.query(
            query_embeddings=[query_emb],
            n_results=3,
            where=filter_meta,  # 元数据过滤
        )

        console.print("🔍 检索结果:")
        for i, (doc, dist, meta) in enumerate(zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ), 1):
            console.print(f"  {i}. [dim]dist={dist:.4f} [{meta['category']}][/]")
            console.print(f"     {doc[:60]}...")

        # 生成回答
        context = "\n".join(results["documents"][0])
        response = await client.chat.completions.create(
            model=MODEL,
            messages=[{
                "role": "user",
                "content": f"根据以下资料回答问题。\n资料：{context}\n问题：{q}",
            }],
            temperature=0,
            max_tokens=200,
        )
        console.print(f"🤖 回答: {response.choices[0].message.content.strip()}")

    console.print(f"\n{'━' * 60}")
    console.print("💡 Chroma 封装了：存储、索引、ANN 搜索、元数据过滤")
    console.print("💡 PersistentClient 数据存磁盘，重启不丢失")
    console.print("💡 where 参数实现元数据过滤，缩小检索范围")


if __name__ == "__main__":
    asyncio.run(main())
