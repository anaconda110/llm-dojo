#!/usr/bin/env python3
# ============================================================
# 阶段 5 - 练习 2：ReAct Agent（手写推理-行动循环）
# 学到什么：
#   - ReAct = Reason + Act：思考 → 行动 → 观察 → 再思考
#   - 与 Function Calling 的区别：ReAct 显式输出推理过程
#   - Agent 循环：直到模型判断"任务完成"才停止
#   - 自主决策：模型自己决定下一步做什么
#
# ReAct 模式 vs Function Calling：
#   - Function Calling：模型返回 tool_calls，你执行
#   - ReAct：模型输出 Thought/Action/Observation 文本，你解析执行
#   - 两者可结合：用 Function Calling 实现工具调用，用 ReAct 的思维链提升推理
# ============================================================
import os
import sys
import json
import re
from dotenv import load_dotenv
from openai import OpenAI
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
client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

# ── 工具实现 ──
def search_wiki(query: str) -> str:
    """模拟百科搜索"""
    db = {
        "Python": "Python 是一种高级编程语言，由 Guido van Rossum 于 1991 年创建。",
        "Docker": "Docker 是容器化平台，2013 年由 dotCloud 公司发布。",
        "RAG": "RAG 是检索增强生成，结合信息检索和大语言模型生成。",
        "Transformer": "Transformer 是 2017 年 Google 提出的神经网络架构。",
    }
    for key, val in db.items():
        if key.lower() in query.lower():
            return val
    return f"未找到关于'{query}'的信息。"

def calculate(expr: str) -> str:
    """安全计算"""
    try:
        allowed = set("0123456789+-*/.() ")
        if not all(c in allowed for c in expr):
            return "错误：不允许的字符"
        return str(eval(expr))
    except Exception as e:
        return f"错误: {e}"

def list_files(directory: str) -> str:
    """列出目录文件"""
    try:
        import os
        files = os.listdir(directory)
        return ", ".join(files[:10])
    except Exception as e:
        return f"错误: {e}"

TOOLS = {
    "search_wiki": {"fn": search_wiki, "desc": "搜索百科知识，参数：query(搜索关键词)"},
    "calculate": {"fn": calculate, "desc": "数学计算，参数：expression(数学表达式)"},
    "list_files": {"fn": list_files, "desc": "列出目录文件，参数：directory(目录路径)"},
}

SYSTEM_PROMPT = """你是一个 ReAct Agent，通过"思考-行动-观察"循环解决问题。

你必须严格按以下格式输出：

Thought: <你的推理过程，分析下一步该做什么>
Action: <工具名称>
Action Input: <工具参数，JSON 格式>

当你获得足够信息后，输出：

Thought: <推理过程>
Final Answer: <最终答案>

可用工具：
{tools}

记住：每轮只输出一个 Thought + 一个 Action/Action Input 或 Final Answer。"""

def parse_response(text: str):
    """解析模型的 ReAct 格式输出"""
    thought = re.search(r"Thought:\s*(.+?)(?=\n[A-Z]|\Z)", text, re.DOTALL)
    action = re.search(r"Action:\s*(\w+)", text)
    action_input = re.search(r"Action Input:\s*(.+?)(?=\n|$)", text)
    final = re.search(r"Final Answer:\s*(.+)", text, re.DOTALL)

    thought_str = thought.group(1).strip() if thought else ""
    
    if final:
        return {"thought": thought_str, "final_answer": final.group(1).strip()}
    
    if action and action_input:
        return {
            "thought": thought_str,
            "action": action.group(1).strip(),
            "action_input": action_input.group(1).strip(),
        }
    
    return {"thought": thought_str, "raw": text}


def run_agent(task: str, max_steps: int = 6):
    """运行 ReAct Agent 循环"""
    console.print(f"\n[bold]🎯 任务: {task}[/]")
    console.print("─" * 60)

    tools_desc = "\n".join(f"- {k}: {v['desc']}" for k, v in TOOLS.items())
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(tools=tools_desc)},
        {"role": "user", "content": task},
    ]

    for step in range(1, max_steps + 1):
        console.print(f"\n[bold yellow]━━ 轮次 {step} ━━[/]")
        
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0,
            max_tokens=400,
        )
        text = response.choices[0].message.content.strip()
        messages.append({"role": "assistant", "content": text})

        parsed = parse_response(text)

        if parsed.get("thought"):
            console.print(f"💭 Thought: {parsed['thought']}")

        if parsed.get("final_answer"):
            console.print(f"✅ Final Answer: {parsed['final_answer']}")
            return parsed["final_answer"]

        if parsed.get("action"):
            action = parsed["action"]
            action_input = parsed["action_input"]
            console.print(f"🔧 Action: {action} | Input: {action_input}")

            if action in TOOLS:
                # 解析 JSON 参数
                try:
                    args = json.loads(action_input) if action_input.startswith("{") else {"query": action_input} if action == "search_wiki" else {"expression": action_input} if action == "calculate" else {"directory": action_input}
                except:
                    args = {"query": action_input}
                
                result = TOOLS[action]["fn"](**args)
                console.print(f"👁 Observation: {result}")
                messages.append({"role": "user", "content": f"Observation: {result}"})
            else:
                console.print(f"[red]❌ 未知工具: {action}[/]")
                messages.append({"role": "user", "content": f"Observation: 工具 {action} 不存在，请使用: {list(TOOLS.keys())}"})
        else:
            console.print(f"[dim]无法解析，原始输出: {text[:200]}[/]")
            break

    console.print("[red]⚠ 超过最大轮次[/]")
    return None


# ── 测试 ──
console.print("=" * 60, style="bold cyan")
console.print("🤖 ReAct Agent Demo", style="bold cyan")
console.print("=" * 60, style="bold cyan")

run_agent("Python 是哪一年创建的？创建者是谁？")
run_agent("计算 (15 + 27) * 3 的结果")
run_agent("当前目录下有哪些文件？")

console.print(f"\n{'━' * 60}")
console.print("💡 ReAct 循环：Thought(思考) → Action(行动) → Observation(观察) → 重复")
console.print("💡 模型自主决定何时调用工具、何时给出最终答案")
console.print("💡 与 Function Calling 可结合：FC 做工具调用，ReAct 做推理框架")
