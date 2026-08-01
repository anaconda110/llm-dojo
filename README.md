# LLM Dojo — 大模型应用全栈学习路线

利用 **Ollama Max + NewAPI** 局域网网关，从零到全栈掌握 LLM 应用开发。

## 快速开始

```bash
# 1. 创建虚拟环境 & 安装依赖
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. 配置（.env 已预填你的 NewAPI 凭据，按需修改模型名）
cp .env.example .env   # 如果还没有 .env
# 编辑 .env 填入你的 OPENAI_API_BASE / OPENAI_API_KEY / DEFAULT_MODEL

# 3. 验证链路通畅
cd stage0
chmod +x *.sh
./01_list_models.sh    # 列出可用模型
./02_chat_basic.sh     # 基础对话
./03_chat_stream.sh    # 流式对话

# 4. 进入阶段 1
cd ../stage1
python 01_chat_cli.py        # 多轮对话 CLI
python 02_stream_chat.py     # 流式打字机效果
python 03_structured_output.py  # 结构化 JSON 提取
python 04_prompt_lab.py      # Prompt 压缩与成本对比
```

## 学习路线总览（7 阶段）

| 阶段 | 目录 | 时间 | 核心能力 | 状态 |
|---|---|---|---|---|
| 0. 环境就绪 | `stage0/` | 0.5d | API 链路理解、curl 验证 | ✅ 已提供 |
| 1. SDK + Prompt | `stage1/` | 1d | OpenAI SDK、多轮对话、流式、结构化输出 | ✅ 已提供 |
| 2. 批处理 + 成本 | `stage2/` | 1d | 并发调用、重试、成本控制 | ✅ 已提供 |
| 3. 容器化 + 网关 | `stage3/` | 1d | Docker 部署、NewAPI 多渠道 | ✅ 已提供 |
| 4. RAG 全链路 | `stage4/` | 2d | 文档切分、embedding、检索、生成 | ✅ 已提供 |
| 5. Agent 编排 | `stage5/` | 2d | Function Calling、ReAct、Dify | ✅ 已提供 |
| 6. 评测 + 工程化 | `stage6/` | 1d | benchmark、监控、安全 | ✅ 已提供 |

---

## 阶段 0：环境就绪（`stage0/`）

**目标**：搞清楚"你的请求从客户端到模型，中间经过了什么"。

请求链路：
```
客户端 → NewAPI（鉴权 / 路由 / 计费）→ Ollama Max（推理）→ 返回
```

| 文件 | 学到什么 |
|---|---|
| `01_list_models.sh` | `/v1/models` 接口，确认链路通畅 |
| `02_chat_basic.sh` | 请求体格式、`messages` 数组、`role`、非流式 JSON 响应 |
| `03_chat_stream.sh` | `stream: true`、SSE 原始格式、`data: [DONE]` |

**验收**：能说出"一个请求经过了几层、每层做了什么"。

---

## 阶段 1：SDK 调用与 Prompt 工程（`stage1/`）

**目标**：从命令行升级到代码，掌握所有 LLM 应用的"原子操作"。

| 文件 | 学到什么 |
|---|---|
| `01_chat_cli.py` | OpenAI SDK 初始化、多轮对话 `messages` 管理、System Prompt |
| `02_stream_chat.py` | `stream=True`、逐 chunk 处理 `delta.content`、打字机效果 |
| `03_structured_output.py` | Few-shot 引导格式、JSON 输出、Pydantic 校验 + 重试 |
| `04_prompt_lab.py` | `tiktoken` 估算 token、啰嗦 vs 精简 prompt 的成本对比 |

**核心概念**：
- **三种调用模式**：一次性、流式、多轮对话
- **Prompt 工程**：System Prompt 设定角色、Few-shot 引导格式、温度调参
- **成本意识**：每一步都显示 token 消耗，培养"省 token = 省额度"的习惯

**验收**：能独立写出"输入文本 → 调 API → 解析结构化输出 → 存文件"的完整脚本。

---

## 后续阶段预告

<details>
<summary>阶段 2：批处理与成本控制</summary>

- 并发调用（`asyncio` + `httpx`）
- 速率限制 + 指数退避重试（`tenacity`）
- 长文本分块（chunking）与 Map-Reduce 摘要
- 批量翻译 / 摘要 / 数据清洗
</details>

<details>
<summary>阶段 3：容器化部署与 API 网关深入</summary>

- Dockerfile / docker-compose 编排
- 部署 open-webui 接入 NewAPI
- NewAPI 多渠道配置（Ollama Max + 本地 Ollama）
- 反向代理
</details>

<details>
<summary>阶段 4：RAG 知识库全链路</summary>

- 手写极简 RAG（不依赖框架）
- LangChain / LlamaIndex 版 RAG
- Embedding + 向量数据库（Chroma / Qdrant）
- 混合检索 + Reranker
- AnythingLLM / Dify / RAGFlow 对比
</details>

<details>
<summary>阶段 5：Function Calling 与 Agent 编排</summary>

- 手写 Function Calling
- ReAct Agent 循环
- Dify Workflow 搭建
- Multi-Agent 协作（CrewAI）
</details>

<details>
<summary>阶段 6：模型评测与工程化</summary>

- `lm-eval-harness` 跑标准 benchmark
- 自建业务评测集 + LLM-as-Judge
- Langfuse 可观测性
- 生产化最佳实践与安全
</details>

---

## 配置说明

### `.env` 文件
```bash
OPENAI_API_BASE=http://192.168.6.229:3000/v1  # NewAPI 地址
OPENAI_API_KEY=sk-xxxx...                       # NewAPI 令牌
DEFAULT_MODEL=qwen3.5:397b                    # 默认模型名
```

### 如何选择模型名
运行 `stage0/01_list_models.sh` 查看 NewAPI 暴露的所有模型，选一个填入 `.env`。
常见值：`qwen3.5:397b`、`deepseek-r1`、`qwen3:235b` 等。

## 目录结构
```
code-dojo2/
├── .env                  # 你的实际配置（已 gitignore）
├── .env.example          # 配置模板
├── .gitignore
├── requirements.txt
├── README.md             # 本文件
├── stage0/               # 阶段 0：环境就绪（curl）
│   ├── 01_list_models.sh
│   ├── 02_chat_basic.sh
│   └── 03_chat_stream.sh
└── stage1/               # 阶段 1：SDK + Prompt 工程
    ├── 01_chat_cli.py
    ├── 02_stream_chat.py
    ├── 03_structured_output.py
    └── 04_prompt_lab.py