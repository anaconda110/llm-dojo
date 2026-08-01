#!/usr/bin/env python3
# ============================================================
# 阶段 5 - 练习 1：手写 Function Calling
# 学到什么：
#   - tools 参数：声明可用工具
#   - 模型判断是否需要调用工具
#   - tool_calls 响应：模型决定调用哪个函数 + 参数
#   - 执行函数 → 结果喂回模型 → 模型继续推理
#
# 完整循环：用户提问 → 模型判断 → 调工具 → 拿结果 → 模型回答
# ============================================================
import os
import sys
import json
from dotenv import load_dotenv
from openai import OpenAI
from rich.console import Console
from rich.json import JSON

env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(env_path)

BASE_URL = os.getenv("OPENAI_API_BASE")
API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("DEFAULT_MODEL", "qwen3.5:397b")

if not BASE_URL or not API_KEY:
    print("❌ 请在 .env 中配置")
    sys.exit(1)

console = Console()
client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

# ── 定义工具（函数）──
# 每个工具的 name + description + parameters 都要让模型"一看就懂"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名称，如北京、上海"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "执行数学计算，支持加减乘除",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "数学表达式，如 2+3*4"},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取本地文件内容",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径"},
                },
                "required": ["path"],
            },
        },
    },
]


# ── 工具的实际实现 ──
def get_weather(city: str) -> str:
    """模拟天气查询（实际中调用天气 API）"""
    mock = {"北京": "晴 25°C", "上海": "多云 28°C", "深圳": "雨 30°C"}
    return mock.get(city, f"{city}: 晴 22°C（模拟数据）")


def calculate(expression: str) -> str:
    """安全计算数学表达式"""
    try:
        # 只允许数字和运算符
        allowed = set("0123456789+-*/.() ")
        if not all(c in allowed for c in expression):
            return "错误：包含不允许的字符"
        result = eval(expression)
        return f"{expression} = {result}"
    except Exception as e:
        return f"计算错误: {e}"


def read_file(path: str) -> str:
    """读取文件内容"""
    try:
        with open(path, "r") as f:
            return f.read()[:200]
    except Exception as e:
        return f"读取失败: {e}"


# 工具名 → 函数的映射
TOOL_MAP = {
    "get_weather": get_weather,
    "calculate": calculate,
    "read_file": read_file,
}


def run_conversation(user_input: str):
    """完整的 Function Calling 循环"""
    console.print(f"\n🧑 用户: {user_input}")

    messages = [
        {"role": "system", "content": "你是一个智能助手，可以查天气、做计算、读文件。根据用户问题决定是否使用工具。"},
        {"role": "user", "content": user_input},
    ]

    # 循环：模型可能需要连续调用多个工具
    for step in range(5):  # 最多 5 轮工具调用
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            temperature=0,
            max_tokens=500,
        )
        msg = response.choices[0].message

        # 如果模型没有调用工具，说明它已经可以回答了
        if not msg.tool_calls:
            console.print(f"🤖 回答: {msg.content}")
            return

        # 模型决定调用工具
        messages.append(msg)  # 把模型的 tool_calls 加入历史

        for tc in msg.tool_calls:
            fn_name = tc.function.name
            fn_args = json.loads(tc.function.arguments)
            console.print(f"🔧 调用工具: {fn_name}({fn_args})")

            # 执行函数
            result = TOOL_MAP[fn_name](**fn_args)
            console.print(f"   → 结果: {result}")

            # 把结果喂回模型
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": str(result),
            })

    console.print("[red]⚠ 超过最大工具调用轮次[/]")


# ── 测试 ──
console.print("=" * 60, style="bold cyan")
console.print("🤖 Function Calling Demo", style="bold cyan")
console.print("=" * 60, style="bold cyan")

run_conversation("北京和上海的天气怎么样？哪个更热？")
run_conversation("帮我算一下 (123 + 456) * 2 等于多少")
run_conversation("读一下 README.md 文件的前几行")
run_conversation("你好，介绍一下你自己")  # 不需要工具的问题

console.print(f"\n{'━' * 60}")
console.print("💡 模型通过 tools 参数知道有哪些工具可用")
console.print("💡 tool_calls 里的 arguments 是模型生成的 JSON 参数")
console.print("💡 把工具执行结果以 role=tool 喂回，模型才能继续推理")
