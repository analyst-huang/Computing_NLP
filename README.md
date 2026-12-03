# Qwen3-1.7B 的 BFCL v4 基线

本项目完成作业 3.1 所需的基础评测：冻结测试样本、使用 Qwen3-1.7B 生成输出、调用 BFCL 官方评分器、按类别和错误类型分析。输出为**子集结果，不是 BFCL v4 官方总分**。3.2 SFT、3.3 深入探索不在此次运行范围内。

## 实验设计

- BFCL 上游仓库：<https://github.com/ShishirPatil/gorilla>，固定提交 `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`；上游评测目录及数据保存在 `third_party/bfcl/`。
- 模型：`Qwen/Qwen3-1.7B`，固定 revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`；原始权重经 SHA-256 校验，BF16，无量化。
- 推理：Transformers，官方 BFCL `QwenFCHandler` 的工具提示及输出解析，非思考模式，贪心解码，每次最多生成 512 tokens，批量大小 4。此处使用自定义 Transformers 推理入口，而评分使用未修改的 BFCL 官方评分器。
- 抽样：以表中类别次序，将每个类别的 ID 按字符串排序；同一个 Python `random.Random(20261115)` 依次对每类无放回随机抽样 50 条，不足 50 条则全部纳入。样本清单为 `config/test_case_ids.json`。

| 类别 | 数量 | 目的 |
|---|---:|---|
| simple_python | 50 | 单个函数与参数生成 |
| multiple | 50 | 多个候选函数中的选择 |
| parallel | 50 | 多次并行函数调用 |
| live_simple | 50 | 用户贡献的单函数场景 |
| live_multiple | 50 | 用户贡献的多候选场景 |
| irrelevance | 50 | 给定工具不适用时避免调用 |
| live_irrelevance | 50 | 用户贡献场景的不适用判断 |
| live_relevance | 16 | 检查相关工具存在时是否输出可解析调用 |

相关性类别的官方指标只判断是否存在可解析调用，并不检查工具选择和参数是否正确；其他上述调用类别以官方 AST 规则检查函数及参数，不是工具实际执行成功率。由于官方不相关评分将解析失败视作无调用，格式错误可能被计为正确；需结合原始输出来解释。

## 复现

需要 Python 3.10、CUDA GPU、足够的显存和存储。模型下载约 4.1 GB；可用 `python3 scripts/download_model.py` 断点续传并校验两个权重文件的 SHA-256。实际环境中系统 PyTorch 为 `2.10.0+cu128`、Transformers 为 `4.57.6`；`config/environment-all-packages.txt` 记录实际环境全部可见包，`config/environment-freeze.txt` 记录虚拟环境中的包（后者含本机路径，迁移时应改成本项目路径）。

下面的安装方法与本次环境一致：先准备可用的 PyTorch/CUDA 与 Transformers，再创建继承系统包的独立环境。若机器没有这些预装包，应先按硬件安装对应版本。

```bash
uv venv --system-site-packages --python /usr/bin/python3.10 .venv
uv pip install --python .venv/bin/python --no-deps -e third_party/bfcl
uv pip install --python .venv/bin/python 'openai>=1.86' 'tree_sitter==0.21.3' 'tree-sitter-java==0.21.0' 'tree-sitter-javascript==0.21.4' python-dotenv overrides 'tenacity>=8.5.0' 'numpy==1.26.4' pandas beautifulsoup4 html2text rank_bm25 networkx 'filelock==3.20.0'
uv pip install --python .venv/bin/python 'anthropic>=0.75.0' 'cohere==5.18.0' 'mistralai==1.7.0' 'google-genai>=1.52.0' qwen-agent 'writer-sdk>=2.1.0' boto3 'datamodel-code-generator==0.25.7' soundfile
uv pip install --python .venv/bin/python 'huggingface-hub==0.35.3' 'tokenizers==0.22.2'
python3 scripts/download_model.py
.venv/bin/python scripts/run_baseline.py
.venv/bin/python scripts/score_baseline.py
.venv/bin/python scripts/summarize_results.py
.venv/bin/python scripts/diagnose_outputs.py
```

`prepare_subset.py` 可重建清单，但不要在增强前后更改它或样本清单。生成支持断点续跑；已有运行配置不一致时会报错。评分前会校验所有选定样本恰好生成一次，未完成或重复时拒绝评分；官方 `--partial-eval` 仅表示相对完整基准的子集，不表示允许本次冻结子集缺题。

## 文件说明

- `config/test_case_ids.json`：固定测试样本 ID。
- `outputs/run_config.json`：模型、版本、推理参数与清单哈希。
- `outputs/result/`：逐样本的原始输出及 token 信息。
- `outputs/score/`：官方评分和失败样本；聚合 CSV 由官方程序生成，但本实验不能引用为 BFCL 总分。
- `outputs/summary.json`：逐类别分数、Wilson 95% 区间、输出截断计数及官方错误标签。
- `outputs/format_diagnostics.json`：可解析调用、无标签、未闭合调用标签及截断情况的辅助统计。
- `3.1_基线评测报告.md`：实验说明、结果及错误分析。

## 测试集隔离

BFCL 测试题及参考答案只能用于本次评价和错误分析，不得用于构建训练样例、检索示例或针对具体测试题写规则。后续增强前后必须使用同一批 ID、同一评分版本、相同思考模式和其余可比的推理设置。
