# LLM Dojo — 学习指南

> 本文档教你如何使用项目中的 24 个练习文件，从零到全栈掌握大模型应用开发。
>
> 核心理念：**不是用来"读"的，是用来"跑+改"的**。每个文件都是可执行的实战练习。

---

## 目录

- [学习方法论](#学习方法论)
- [第一步：准备环境](#第一步准备环境)
- [阶段 0：理解 API 链路](#阶段-0理解-api-链路30-分钟)
- [阶段 1：掌握 SDK 原子操作](#阶段-1掌握-sdk-原子操作1-2-小时)
- [阶段 2：批处理与成本控制](#阶段-2批处理与成本控制2-3-小时)
- [阶段 3：容器化部署](#阶段-3容器化部署1-小时)
- [阶段 4：RAG 知识库全链路](#阶段-4rag-知识库全链路半天)
- [阶段 5：Agent 与 Function Calling](#阶段-5agent-与-function-calling半天)
- [阶段 6：模型评测与工程化](#阶段-6模型评测与工程化1-2-小时)
- [6 天学习节奏表](#6-天学习节奏表)
- [核心原则](#核心原则)
- [常见问题](#常见问题)

---

## 学习方法论

### 边跑边改，三步法

每跑完一个练习文件，做三件事：

1. **看输出**：对照代码注释，理解每一行输出对应代码的哪一行
2. **改参数**：改一个问题/模型名/参数，再跑一次，观察变化
3. **说一遍**：用自己的话复述"这段代码做了什么、为什么这么做"

### 为什么这样学？

- 大模型应用开发是"经验驱动"的——你必须亲手调过 API 才知道 token 怎么算、流式怎么处理
- 读代码只能理解语法，跑代码才能理解行为
- 改参数是最好的理解方式：改了温度看输出变化，改了并发数看速度变化

---

## 第一步：准备环境

```bash
cd /home/oraw/projects/test/code-dojo2
pip install -r requirements.txt
```

如果后面要跑 RAG（阶段 4）：
```bash
pip install chromadb
```

确认 `.env` 文件已配置：
```bash
cat .env
# 应包含：
# OPENAI_API_BASE=http://192.168.6.229:3000/v1
# OPENAI_API_KEY=sk-xxx...
# DEFAULT_MODEL=qwen3.5:397b
```

---

## 阶段 0：理解 API 链路（30 分钟）

**目标**：搞清楚"你的请求从客户端到模型，中间经过了什么"

### 跑什么

```bash
cd stage0
chmod +x *.sh
./01_list_models.sh    # 列出可用模型
./02_chat_basic.sh     # 基础对话（非流式）
./03_chat_stream.sh    # 流式对话（SSE）
```

### 看什么

- `01_list_models.sh`：返回的 JSON 里有几个模型？每个模型的 `id` 是什么？
- `02_chat_basic.sh`：`response.choices[0].message.content` 是回答，`usage` 字段是 token 消耗
- `03_chat_stream.sh`：输出不是一整块 JSON，而是很多行 `data: {...}`，最后一行是 `data: [DONE]`

### 改什么

- 把 `02_chat_basic.sh` 里的问题改成你自己的问题
- 把 `.env` 里的 `DEFAULT_MODEL` 换成另一个模型（如 `deepseek-v4-pro`），再跑一次
- 把 `03_chat_stream.sh` 的 `max_tokens` 从 300 改成 50，看输出是否被截断

### 学到什么

- 请求链路：客户端 → NewAPI（鉴权/路由/计费）→ Ollama Max（推理）→ 返回
- OpenAI 兼容接口的标准格式：`messages` 数组、`role`、`temperature`、`stream`
- 非流式 vs 流式的区别：一次性返回 vs 逐 token 返回
- token 是什么：`prompt_tokens` + `completion_tokens` = `total_tokens`

---

## 阶段 1：掌握 SDK 原子操作（1-2 小时）

**目标**：从命令行升级到代码，掌握所有 LLM 应用的"原子操作"

### 跑什么

```bash
cd stage1
python 01_chat_cli.py        # 交互式多轮对话
python 02_stream_chat.py    # 流式打字机效果
python 03_structured_output.py  # 结构化 JSON 提取
python 04_prompt_lab.py      # Prompt 压缩与 token 成本对比
```

### 看什么

- `01_chat_cli.py`：`messages` 数组怎么维护对话历史，`/clear` 怎么清空
- `02_stream_chat.py`：`stream=True` 时 `delta.content` 怎么拼接
- `03_structured_output.py`：Few-shot 示例怎么教模型输出 JSON，Pydantic 怎么校验
- `04_prompt_lab.py`：啰嗦 prompt vs 精简 prompt 的 token 消耗差多少

### 改什么

| 文件 | 改什么 | 观察什么 |
|---|---|---|
| `01_chat_cli.py` | System Prompt 改成"你是一个毒舌程序员" | 回答语气变化 |
| `01_chat_cli.py` | `temperature` 从 0.7 改成 0.1 和 1.5 | 回答的确定性/创造性变化 |
| `03_structured_output.py` | 加一个新字段 `sentiment`，改 Few-shot 示例 | 模型能否提取情感 |
| `04_prompt_lab.py` | `PROMPT_A` 和 `PROMPT_B` 换成你自己的任务 | 哪个 prompt 效果更好、更省 token |

### 学到什么

- 三种调用模式：一次性、流式、多轮对话
- Prompt 工程：System Prompt 设定角色、Few-shot 引导格式、温度调参
- 成本意识：每一步都显示 token 消耗，省 token = 省额度

---

## 阶段 2：批处理与成本控制（2-3 小时）

**目标**：学会"让模型一次处理大量数据"——限时额度下最划算的用法

### 跑什么

```bash
cd stage2
python 04_data_cleaner.py        # 批量数据清洗（最直观）
python 01_serial_vs_concurrent.py  # 串行 vs 并发性能对比
python 03_chunk_summarize.py     # Map-Reduce 长文档摘要
python 02_retry_and_errors.py    # 重试与错误处理
```

### 看什么

- `04_data_cleaner.py`：10 条脏数据变成结构化 JSON，消耗多少 token，用了多长时间
- `01_serial_vs_concurrent.py`：串行和并发的加速比是多少（通常 3-5 倍）
- `03_chunk_summarize.py`：长文本怎么切分，Map 阶段怎么并发，Reduce 怎么汇总
- `02_retry_and_errors.py`：30% 随机失败时，重试后成功率从 70% 提升到多少

### 改什么

| 文件 | 改什么 | 观察什么 |
|---|---|---|
| `04_data_cleaner.py` | `DIRTY_DATA` 换成你自己的数据 | 清洗效果 |
| `01_serial_vs_concurrent.py` | `max_concurrent` 从 5 改成 10、20 | 加速比变化，是否触发限流 |
| `03_chunk_summarize.py` | `chunk_size` 从 500 改成 200 和 1000 | 分块数量和摘要质量变化 |
| `03_chunk_summarize.py` | `overlap` 从 50 改成 0 | 边界信息是否丢失 |
| `02_retry_and_errors.py` | 随机失败概率从 0.3 改成 0.5 | 重试多少次才能成功 |

### 学到什么

- 并发调用：`asyncio.Semaphore` 控制最大并发数，`asyncio.gather` 保持顺序
- 速率限制：并发数不是越大越好，太高被网关 429 拒绝
- 重试策略：`tenacity` 指数退避，只重试临时性错误
- 成本控制：记录每次任务的 token 消耗，评估"这个任务值不值用大模型"

---

## 阶段 3：容器化部署（1 小时）

**目标**：从"写脚本"升级到"部署服务"

### 跑什么

```bash
# 如果有 Docker
cd stage3
docker compose -f 01_openwebui-compose.yml up -d
# 浏览器打开 http://localhost:3001
# 首次注册管理员账号，然后在设置里确认已接入你的 NewAPI
```

### 读什么

- `01_openwebui-compose.yml`：环境变量怎么注入，端口映射怎么配，卷怎么持久化
- `02_Dockerfile`：FROM → WORKDIR → COPY → RUN → CMD 的结构
- `03_newapi_channels.md`：NewAPI 多渠道配置步骤（优先级、权重、模型重定向）

### 改什么

- 在 `01_openwebui-compose.yml` 里把端口从 3001 改成 8080，重新启动
- 在 NewAPI 后台按 `03_newapi_channels.md` 的步骤配两个渠道（主+备），观察路由

### 学到什么

- Docker Compose 编排：多容器、环境变量、端口映射、数据卷
- NewAPI 网关深入：渠道、优先级、权重、模型重定向、fallback
- 为什么 AI 项目都用环境变量配 API key：安全 + 灵活 + 12-factor app

---

## 阶段 4：RAG 知识库全链路（半天）

**目标**：理解所有"知识库问答"产品的底层，从文档到回答的完整链路

> ⚠️ 这是最重要的阶段，请确保充分练习

### 跑什么

```bash
cd stage4
pip install chromadb  # 先装依赖

python 01_minimal_rag.py    # 先跑手写版！
python 02_chroma_rag.py     # 再跑框架版
```

### 看什么

**`01_minimal_rag.py`（手写版——理解原理的关键）**：
- 文档怎么变成向量（embedding API）
- 余弦相似度怎么算（纯数学，不用库）
- 检索结果怎么拼进 prompt
- 没有相关文档时，模型怎么回答"资料中未找到"

**`02_chroma_rag.py`（框架版——对比学习）**：
- Chroma 封装了什么：存储、索引、ANN 搜索、元数据过滤
- `where` 参数怎么做元数据过滤（只搜"编程"类文档）

### 改什么

| 文件 | 改什么 | 观察什么 |
|---|---|---|
| `01_minimal_rag.py` | `DOCUMENTS` 换成你公司的 FAQ/产品文档 | 检索效果 |
| `01_minimal_rag.py` | `top_k` 从 3 改成 1 | 回答质量下降（信息不够） |
| `01_minimal_rag.py` | `top_k` 从 3 改成 8 | 回答是否引入噪声 |
| `01_minimal_rag.py` | Prompt 里加"用 [1][2] 标注引用来源" | 模型能否溯源 |
| `02_chroma_rag.py` | 加更多文档，加元数据标签 | 元数据过滤效果 |

### 学到什么

- RAG = Embedding（向量化）→ 检索（相似度）→ 生成（LLM）
- 为什么不能直接全塞进 context：token 限制 + 成本 + 检索精度
- 分块策略：chunk_size 和 overlap 的权衡
- 向量数据库 vs 纯内存计算的区别（ANN 算法加速）
- 引用溯源：让模型标注信息来源

---

## 阶段 5：Agent 与 Function Calling（半天）

**目标**：让大模型从"只会说话"变成"能调用工具、能多步行动"

### 跑什么

```bash
cd stage5
python 01_function_calling.py  # 看模型自动选择调工具
python 02_react_agent.py       # 看 ReAct 思考循环
```

### 看什么

**`01_function_calling.py`**：
- `tools` 参数怎么声明工具（name + description + parameters）
- 模型返回 `tool_calls` 时，你怎么执行函数
- 执行结果怎么以 `role=tool` 喂回模型
- 模型什么时候不调工具（直接回答）

**`02_react_agent.py`**：
- Thought（思考）→ Action（行动）→ Observation（观察）的循环
- 模型怎么自主决定"任务完成了"并给出 Final Answer
- 与 Function Calling 的区别

### 改什么

| 文件 | 改什么 | 观察什么 |
|---|---|---|
| `01_function_calling.py` | 加一个新工具 `send_email(to, subject, body)` | 模型会不会自动调用 |
| `01_function_calling.py` | 问"你好"（不需要工具的问题） | 模型是否直接回答 |
| `02_react_agent.py` | 任务改成"查 Python 创建者，算他创建时年龄的平方" | Agent 怎么多步完成 |
| `02_react_agent.py` | `max_steps` 从 6 改成 2 | 复杂任务是否会中断 |

### 学到什么

- Function Calling：模型判断要不要调工具 → 你执行 → 结果喂回 → 模型继续
- ReAct 模式：显式推理过程，模型自主决策
- 工具设计原则：描述要清晰、粒度要合适、参数要 JSON Schema

---

## 阶段 6：模型评测与工程化（1-2 小时）

**目标**：从"能跑"到"能评估、能上线、能维护"

### 跑什么

```bash
cd stage6
python 01_model_eval.py  # 多模型评测对比
```

### 看什么

- 3 个模型在同一组题上的得分对比
- LLM-as-Judge 怎么自动打分
- 哪个模型在数学/知识/代码上更强

### 改什么

| 文件 | 改什么 | 观察什么 |
|---|---|---|
| `01_model_eval.py` | `EVAL_SET` 加你自己的评测题 | 模型在你业务场景的表现 |
| `01_model_eval.py` | `JUDGE_MODEL` 换一个模型 | 打分是否一致（裁判偏差） |
| `01_model_eval.py` | `MODELS` 列表加更多模型 | 更多模型对比 |

### 读什么

- `02_production_practices.md`：错误处理与降级、输出校验、可观测性、安全防御
- `03_lm_eval_guide.md`：用 `lm-eval-harness` 跑标准 benchmark 的完整命令

### 学到什么

- 为什么凭感觉聊天不靠谱：你只测了 0.1% 的场景
- LLM-as-Judge：用模型给模型打分，可扩展到大批量
- 标准 benchmark：MMLU/GSM8K/HumanEval 怎么跑、怎么解读
- 生产化：降级链、Pydantic 校验、Langfuse 追踪、Prompt Injection 防御

---

## 6 天学习节奏表

| 日期 | 做什么 | 时长 | 核心产出 |
|---|---|---|---|
| 第 1 天 | 阶段 0 + 1 | 2-3h | 能跑通 curl + Python SDK，理解流式和多轮对话 |
| 第 2 天 | 阶段 2 | 2-3h | 能写批量处理脚本，理解并发和成本 |
| 第 3 天 | 阶段 3 + 4（前半） | 3h | 部署 open-webui，跑通手写 RAG |
| 第 4 天 | 阶段 4（后半） | 3h | 跑通 Chroma RAG，做优化实验 |
| 第 5 天 | 阶段 5 | 3h | 跑通 Function Calling + ReAct Agent |
| 第 6 天 | 阶段 6 | 2h | 跑通模型评测，读生产化指南 |

---

## 核心原则

1. **先跑通，再理解**：不要一开始就逐行读代码，先跑起来看效果
2. **改一个参数看变化**：每跑完一个脚本，改一个东西再跑，对比差异
3. **用你自己的数据**：把示例数据换成你真实需要处理的任务
4. **关注 token 消耗**：每次运行都看 token 数，建立成本直觉
5. **不会的问 AI**：跑出问题或看不懂某段代码，直接把代码贴给 AI 问

---

## 常见问题

### Q: 运行脚本报错 `ModuleNotFoundError: No module named 'xxx'`
```bash
pip install xxx  # 按提示安装缺失的包
```

### Q: API 调用报 429（限流）
- 降低并发数（`max_concurrent` 从 5 改成 2-3）
- 加重试逻辑（参考 `stage2/02_retry_and_errors.py`）

### Q: 流式输出报 `list index out of range`
- 最后一个 chunk 的 `choices` 可能为空（只携带 usage 统计）
- 加判断：`if not chunk.choices: continue`

### Q: 模型不返回 JSON
- 在 prompt 里加 Few-shot 示例（参考 `stage1/03_structured_output.py`）
- 用 `temperature=0` 提高确定性
- 清理可能的 markdown 包裹（` ```json ... ``` `）

### Q: RAG 检索效果不好
- 调 `chunk_size`（太大粒度粗，太小截断语义）
- 调 `top_k`（太少漏信息，太多加噪声）
- 加 `overlap` 防止边界信息丢失
- 参考 `stage4/03_rag_optimization.md` 的优化指南

### Q: Function Calling 模型不调工具
- 检查 `description` 是否清晰描述了"什么时候用这个工具"
- 检查 `parameters` 的 JSON Schema 是否正确
- 有些模型对 Function Calling 支持不好，换 `qwen3.5:397b` 或 `kimi-k3` 试试

---

## 可用模型参考

你的 NewAPI 暴露了 19 个模型，推荐用法：

| 模型 | 推荐场景 |
|---|---|
| `qwen3.5:397b` | 默认通用，中文强，推荐起步用 |
| `deepseek-v4-pro` | 复杂推理、代码 |
| `deepseek-v4-flash` | 快速响应、轻量任务 |
| `kimi-k3` | 长文档处理 |
| `kimi-k2.7-code` | 代码生成 |
| `mistral-large-3:675b` | 英文场景 |
| `gpt-oss:20b` | 省额度、快速测试 |
