#!/usr/bin/env python3
# ============================================================
# 阶段 2 - 练习 4：批量数据清洗器
# 学到什么：
#   - 用 LLM 做数据标准化的完整流程
#   - 并发 + 重试 + 结果校验的组合实战
#   - JSON Lines 格式输出（每行一条 JSON，方便流式处理）
#   - 成本统计：总 token 消耗 + 每条平均成本
# ============================================================
import os
import sys
import json
import asyncio
import time
from dotenv import load_dotenv
from openai import AsyncOpenAI
from rich.console import Console
from rich.table import Table

env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(env_path)

BASE_URL = os.getenv("OPENAI_API_BASE")
API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("DEFAULT_MODEL", "qwen3.5:397b")

if not BASE_URL or not API_KEY:
    print("❌ 请在 .env 中配置 OPENAI_API_BASE 和 OPENAI_API_KEY")
    sys.exit(1)

console = Console()

# ── 脏数据：格式不统一的联系人信息 ──
DIRTY_DATA = [
    "张三，手机13800138000，在北京海淀工作，是个工程师",
    "李四 电话: 139-1234-5678 地址: 上海浦东 职位: 产品经理",
    "王五/M/13700001111/深圳南山/设计师",
    "赵六  18687654321  广州天河区  销售",
    "name: 钱七, phone: 15901234567, city: 杭州西湖, job: 数据分析师",
    "孙八-18899998888-成都高新区-运维工程师",
    "周九  微信:zhou9  电话13555667788  重庆渝中  法务",
    "吴十的电话是13344445556，在西安雁塔区做测试",
    "郑十一 / 13122223333 / 武汉光谷 / 运营总监",
    "冯十二，手机号15666667777，南京玄武区，开发",
]


def build_prompt(record: str) -> list[dict]:
    """构造清洗 prompt，要求输出标准 JSON"""
    return [
        {
            "role": "system",
            "content": (
                "你是数据清洗助手。从用户输入的联系人信息中提取结构化数据。"
                "严格返回 JSON 格式："
                '{"name":"姓名","phone":"手机号(纯数字)","city":"城市","job":"职业"}'
                "只返回 JSON，不要多余文字。"
            ),
        },
        # Few-shot 示例
        {"role": "user", "content": "张三，手机13800138000，在北京海淀工作，是个工程师"},
        {"role": "assistant", "content": '{"name":"张三","phone":"13800138000","city":"北京","job":"工程师"}'},
        {"role": "user", "content": record},
    ]


async def clean_one(
    client: AsyncOpenAI, record: str, semaphore: asyncio.Semaphore
) -> dict | None:
    """清洗单条数据，返回标准化的 dict"""
    async with semaphore:
        try:
            response = await client.chat.completions.create(
                model=MODEL,
                messages=build_prompt(record),
                temperature=0,
                max_tokens=100,
            )
            raw = response.choices[0].message.content.strip()
            # 清理可能的 markdown 包裹
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            data = json.loads(raw)
            # 简单校验
            if "name" not in data or "phone" not in data:
                return None
            data["_tokens"] = response.usage.total_tokens if response.usage else 0
            return data
        except Exception as e:
            return {"name": "ERROR", "phone": "", "city": "", "job": "", "error": str(e), "_tokens": 0}


async def main():
    client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)

    console.print("=" * 60, style="bold cyan")
    console.print("🤖 批量数据清洗器  |  并发 + 结构化", style="bold cyan")
    console.print("=" * 60, style="bold cyan")
    console.print(f"📝 清洗 {len(DIRTY_DATA)} 条脏数据\n")

    # ── 并发清洗 ──
    semaphore = asyncio.Semaphore(5)
    start = time.time()
    results = await asyncio.gather(
        *[clean_one(client, r, semaphore) for r in DIRTY_DATA]
    )
    elapsed = time.time() - start

    # ── 统计 ──
    success = [r for r in results if r and r.get("name") != "ERROR"]
    failed = [r for r in results if not r or r.get("name") == "ERROR"]
    total_tokens = sum(r.get("_tokens", 0) for r in success)

    # ── 结果表格 ──
    table = Table(title="清洗结果", show_header=True, header_style="bold magenta")
    table.add_column("#", style="dim", width=3)
    table.add_column("姓名", style="cyan")
    table.add_column("手机号", style="green")
    table.add_column("城市", style="yellow")
    table.add_column("职业", style="blue")

    for i, r in enumerate(results, 1):
        if r and r.get("name") != "ERROR":
            table.add_row(str(i), r.get("name", ""), r.get("phone", ""),
                         r.get("city", ""), r.get("job", ""))
        else:
            table.add_row(str(i), "[red]ERROR[/]", "-", "-", "-")

    console.print(table)

    # ── 成本统计 ──
    console.print(f"\n{'━' * 60}")
    console.print("📊 统计:", style="bold")
    console.print(f"  成功: {len(success)}/{len(DIRTY_DATA)}")
    console.print(f"  失败: {len(failed)}")
    console.print(f"  耗时: {elapsed:.1f}s")
    console.print(f"  总 token: {total_tokens}")
    if success:
        console.print(f"  每条平均: {total_tokens/len(success):.0f} tokens")
    console.print()

    # ── 输出 JSON Lines ──
    output_path = os.path.join(os.path.dirname(__file__), "cleaned_data.jsonl")
    with open(output_path, "w", encoding="utf-8") as f:
        for r in success:
            # 去掉内部字段
            clean = {k: v for k, v in r.items() if not k.startswith("_")}
            f.write(json.dumps(clean, ensure_ascii=False) + "\n")
    console.print(f"💾 已保存到: {output_path}")

    console.print(f"\n💡 批处理三件套：并发(Semaphore) + 重试(tenacity) + 校验(json.loads)")
    console.print(f"💡 JSON Lines 格式：每行一条 JSON，方便后续流式处理")
    console.print(f"💡 成本统计帮你评估：这个任务值不值得用大模型")


if __name__ == "__main__":
    asyncio.run(main())