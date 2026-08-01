#!/usr/bin/env python3
# ============================================================
# 阶段 1 - 练习 3：结构化输出（JSON 提取）
# 学到什么：
#   - Few-shot 示例引导格式
#   - 让模型返回 JSON
#   - 用 Pydantic 校验返回格式
#   - 解析失败时的重试策略
# ============================================================
import os
import sys
import json
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(env_path)

BASE_URL = os.getenv("OPENAI_API_BASE")
API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("DEFAULT_MODEL", "qwen3.5:397b")

if not BASE_URL or not API_KEY:
    print("❌ 请在 .env 中配置 OPENAI_API_BASE 和 OPENAI_API_KEY")
    sys.exit(1)

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)


# 定义期望的输出结构
class PersonInfo(BaseModel):
    name: str
    age: int | None = None
    occupation: str | None = None
    location: str | None = None
    event: str


SYSTEM_PROMPT = """你是一个信息提取助手。从用户给出的新闻文本中提取关键信息，严格返回 JSON 格式。

输出格式：
{"name": "人物姓名", "age": 年龄或null, "occupation": "职业或null", "location": "地点或null", "event": "事件描述"}

只返回 JSON，不要添加任何解释或 markdown 标记。"""

# Few-shot 示例——教会模型输出格式
FEW_SHOT_EXAMPLES = [
    {
        "role": "user",
        "content": "昨天，35岁的工程师张三在上海发布了一款新的开源数据库。",
    },
    {
        "role": "assistant",
        "content": '{"name": "张三", "age": 35, "occupation": "工程师", "location": "上海", "event": "发布了一款新的开源数据库"}',
    },
    {
        "role": "user",
        "content": "李华在巴黎获得了国际物理学奖，她是一位著名的物理学家。",
    },
    {
        "role": "assistant",
        "content": '{"name": "李华", "age": null, "occupation": "物理学家", "location": "巴黎", "event": "获得了国际物理学奖"}',
    },
]

# 要提取的测试文本
TEST_TEXTS = [
    "王芳今天在北京大学发表了关于人工智能的演讲，她是一名人工智能研究员。",
    "45 岁的 CEO 马克在旧金山宣布公司获得 1 亿美元融资。",
    "昨天赵六在杭州的云栖大会上展示了新的量子计算原型机，赵六是量子物理教授。",
]


def extract_info(text: str, max_retries: int = 2) -> PersonInfo | None:
    """从文本中提取结构化信息，带格式校验和重试"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *FEW_SHOT_EXAMPLES,
        {"role": "user", "content": text},
    ]

    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=0,    # 结构化提取用低温度，保证确定性
                max_tokens=200,
            )
            raw = response.choices[0].message.content.strip()

            # 尝试清理可能的多余标记（有些模型会加 ```json ... ```）
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()

            data = json.loads(raw)
            return PersonInfo(**data)

        except (json.JSONDecodeError, ValidationError) as e:
            print(f"  ⚠️ 解析失败（尝试 {attempt + 1}/{max_retries + 1}）: {e}")
            if attempt < max_retries:
                # 把错误信息喂回模型，让它修正
                messages.append({"role": "assistant", "content": raw})
                messages.append({
                    "role": "user",
                    "content": f"格式错误：{e}。请只返回纯 JSON，不要多余文字。",
                })
        except Exception as e:
            print(f"  ❌ API 调用失败: {e}")
            return None

    return None


print("=" * 60)
print(f"🤖 结构化输出 Demo  |  模型: {MODEL}")
print("=" * 60)

for i, text in enumerate(TEST_TEXTS, 1):
    print(f"\n{'─' * 60}")
    print(f"📝 输入 {i}: {text}")
    result = extract_info(text)
    if result:
        print(f"✅ 提取结果:")
        print(f"   姓名: {result.name}")
        print(f"   年龄: {result.age}")
        print(f"   职业: {result.occupation}")
        print(f"   地点: {result.location}")
        print(f"   事件: {result.event}")
    else:
        print(f"❌ 提取失败")

print(f"\n{'─' * 60}")
print("💡 Few-shot 示例是教模型输出格式的最可靠方式")
print("💡 temperature=0 让输出更稳定，适合信息提取类任务")
print("💡 Pydantic 校验确保即使模型输出不规范也能捕获错误并重试")