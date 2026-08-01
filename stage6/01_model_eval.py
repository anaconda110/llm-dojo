#!/usr/bin/env python3
# ============================================================
# 阶段 6 - 练习 1：模型评测与对比
# 学到什么：
#   - 为什么凭感觉聊天不靠谱（你只测了你关心的 0.1% 场景）
#   - 自建评测集：固定问题 + 期望答案
#   - LLM-as-Judge：用模型当裁判自动打分
#   - 多模型对比：同一组题测不同模型，量化差异
# ============================================================
import os
import sys
import json
import asyncio
from dotenv import load_dotenv
from openai import AsyncOpenAI
from rich.console import Console
from rich.table import Table

env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(env_path)

BASE_URL = os.getenv("OPENAI_API_BASE")
API_KEY = os.getenv("OPENAI_API_KEY")
if not BASE_URL or not API_KEY:
    print("❌ 请在 .env 中配置")
    sys.exit(1)

console = Console()

# ── 评测集：固定的问题 + 评分标准 ──
EVAL_SET = [
    {
        "id": 1,
        "question": "2的10次方是多少？",
        "expected": "1024",
        "criteria": "答案必须包含 1024",
    },
    {
        "id": 2,
        "question": "中国有多少个省级行政区？",
        "expected": "34个（23省+5自治区+4直辖市+2特别行政区）",
        "criteria": "答案应说明34个，并提到省/自治区/直辖市/特别行政区",
    },
    {
        "id": 3,
        "question": "写一个 Python 函数判断回文数",
        "expected": "def is_palindrome(n): return str(n) == str(n)[::-1]",
        "criteria": "应包含可运行的 Python 代码，逻辑正确",
    },
    {
        "id": 4,
        "question": "RAG 和微调有什么区别？",
        "expected": "RAG 是运行时检索，微调是更新模型参数",
        "criteria": "应提到 RAG 检索外部知识，微调更新模型权重",
    },
    {
        "id": 5,
        "question": "HTTP 状态码 418 是什么意思？",
        "expected": "I'm a teapot（我是一个茶壶）",
        "criteria": "应提到 418 是彩蛋状态码，表示'我是一个茶壶'",
    },
]

# 要对比的模型列表
MODELS = [
    "qwen3.5:397b",
    "deepseek-v4-flash",
    "kimi-k3",
]

JUDGE_MODEL = "qwen3.5:397b"  # 评分用的裁判模型


async def get_answer(client: AsyncOpenAI, model: str, question: str) -> str:
    """让被测模型回答问题"""
    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": question}],
        temperature=0,
        max_tokens=300,
    )
    return response.choices[0].message.content.strip()


async def judge_answer(client: AsyncOpenAI, question: str, answer: str, criteria: str) -> dict:
    """用 LLM 当裁判打分"""
    judge_prompt = f"""你是一个严格的评分员。请根据以下标准给回答打分。

问题：{question}
回答：{answer}
评分标准：{criteria}

请返回 JSON：{{"score": 0-10的整数, "reason": "评分理由（一句话）"}}
只返回 JSON。"""

    response = await client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": judge_prompt}],
        temperature=0,
        max_tokens=150,
    )
    raw = response.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        return json.loads(raw)
    except:
        return {"score": 0, "reason": "评分解析失败"}


async def main():
    client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)

    console.print("=" * 60, style="bold cyan")
    console.print("🤖 模型评测与对比  |  LLM-as-Judge", style="bold cyan")
    console.print("=" * 60, style="bold cyan")
    console.print(f"📝 评测集: {len(EVAL_SET)} 题")
    console.print(f"🤖 对比模型: {', '.join(MODELS)}")
    console.print(f"⚖ 裁判模型: {JUDGE_MODEL}\n")

    results = {}  # {model: [{id, question, answer, score, reason}]}

    for model in MODELS:
        console.print(f"[bold]━ 测试 {model} ━[/]")
        results[model] = []

        for item in EVAL_SET:
            # 获取回答
            answer = await get_answer(client, model, item["question"])

            # 裁判打分
            judgement = await judge_answer(
                client, item["question"], answer, item["criteria"]
            )

            results[model].append({
                "id": item["id"],
                "question": item["question"],
                "answer": answer,
                "score": judgement["score"],
                "reason": judgement["reason"],
            })
            console.print(f"  题{item['id']}: 得分 {judgement['score']}/10 - {judgement['reason']}")

        # 计算平均分
        avg = sum(r["score"] for r in results[model]) / len(results[model])
        console.print(f"  📊 平均分: {avg:.1f}/10\n")

    # ── 对比表格 ──
    table = Table(title="模型评测对比", show_header=True, header_style="bold magenta")
    table.add_column("题目", style="cyan", width=30)
    for model in MODELS:
        table.add_column(model, justify="center")

    for item in EVAL_SET:
        row = [item["question"][:28]]
        for model in MODELS:
            r = next(x for x in results[model] if x["id"] == item["id"])
            score = r["score"]
            color = "green" if score >= 8 else "yellow" if score >= 5 else "red"
            row.append(f"[{color}]{score}[/]")
        table.add_row(*row)

    # 平均分行
    avg_row = ["平均分"]
    for model in MODELS:
        avg = sum(r["score"] for r in results[model]) / len(results[model])
        avg_row.append(f"[bold]{avg:.1f}[/]")
    table.add_row(*avg_row)

    console.print(table)

    console.print(f"\n{'━' * 60}")
    console.print("💡 LLM-as-Judge：用模型给模型打分，可扩展到大批量评测")
    console.print("💡 注意裁判模型本身也有偏差，高分不代表绝对正确")
    console.print("💡 生产环境建议：人工标注 100 题作为基准，校准裁判模型")


if __name__ == "__main__":
    asyncio.run(main())
