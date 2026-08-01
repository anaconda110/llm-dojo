# 阶段 6 - 练习 3：标准 Benchmark 评测（lm-eval-harness）
#
# 学到什么：
#   - 标准化 benchmark 的意义：可复现、可对比
#   - 常见 benchmark：MMLU / GSM8K / HumanEval / C-Eval
#   - 用 lm-eval-harness 跑评测
#   - 评测结果的解读
#
# ── 常见 Benchmark ──
#
# | Benchmark  | 考察能力      | 题数    | 评分方式       |
# |-----------|--------------|--------|---------------|
# | MMLU      | 多领域知识     | 14042  | 多选题准确率    |
# | GSM8K     | 小学数学推理   | 1319   | 答案精确匹配    |
# | HumanEval | Python 代码   | 164    | 单元测试通过率  |
# | C-Eval    | 中文综合能力   | 13948  | 多选题准确率    |
# | BBH       | 复杂推理      | 6511   | 准确率         |
#
# ── 安装 lm-eval-harness ──
#
# pip install lm-eval
#
# ── 通过 NewAPI 跑评测 ──
#
# lm-eval --model openai-completions \
#   --model_args model=qwen3.5:397b,base_url=http://192.168.6.229:3000/v1,api_key=sk-xxx \
#   --tasks gsm8k \
#   --limit 50 \
#   --output_path ./eval_results
#
# 参数说明：
#   --model: 使用 OpenAI 兼容接口
#   --model_args: 模型名 + 你的 NewAPI 地址
#   --tasks: 选评测集（gsm8k / mmlu / humaneval）
#   --limit 50: 只跑 50 题（省 token，正式评测去掉此参数）
#   --output_path: 结果保存路径
#
# ── 跑多个模型对比 ──
#
# for model in qwen3.5:397b deepseek-v4-flash kimi-k3; do
#   lm-eval --model openai-completions \
#     --model_args model=$model,base_url=http://192.168.6.229:3000/v1,api_key=sk-xxx \
#     --tasks gsm8k,mmlu \
#     --limit 100 \
#     --output_path ./eval_results/$model
# done
#
# ── 结果解读 ──
#
# GSM8K 示例输出：
#   "exact_match,strict-match": 0.72  → 72% 的题答对了
#   如果 < 0.3：数学能力较弱
#   如果 0.3-0.6：中等
#   如果 > 0.7：较强
#
# MMLU 示例输出：
#   "acc,none": 0.65  → 65% 的多选题选对了
#   MMLU 分 57 个子科目，可看分科目成绩
#
# ── 注意事项 ──
#
# 1. limit 参数控制题数，省 token 时用
# 2. 不同模型的 prompt 格式可能不同，影响分数
# 3. 温度设 0 保证可复现
# 4. 评测分数 ≠ 实际效果，只是参考
# 5. 5 小时额度下：跑 limit=50 的子集足够看趋势
