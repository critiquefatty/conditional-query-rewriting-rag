## TraceFuse

[Paper](tracefuse/manuscript.pdf) | [Code and experiment results](tracefuse/) | [Overleaf source](tracefuse/overleaf.zip) | [Reproduction package](tracefuse/research-companion.zip)

[Attention-Driven Dual-Level State Feedback](tracefuse/state-feedback/) includes the follow-up [manuscript](tracefuse/state-feedback/cvpr_paper_state_feedback/main.pdf), experiment code, and reported metrics.

# Conditional Query Rewriting for Efficient Conversational RAG

这个课程项目研究多轮 RAG 中哪些用户问题值得调用模型改写。有历史时，遇到很短或带指代的追问，系统用 Qwen3-4B 根据最近两轮问答改写。其他轮次用原问题。所有方法都使用同一个 BM25 检索器。

## 主要结果

MultiDoc2Dial 主实验使用 **4,110 个官方结构段落**。验证集有 4,427 个可评分轮次，独立测试集有 4,335 个可评分轮次。Hit@5 统计前五条检索结果中至少有一个包含人工标注证据片段的轮次比例。

| 测试集方法 | Hit@5 | 改写次数 |
| --- | ---: | ---: |
| 仅当前轮 | 41.01% | 0 |
| 固定最近两轮改写 | 58.02% | 3,674 |
| 条件改写 | 57.83% | 2,702 |

条件改写少调用 **26.5%**，Hit@5 低 **0.18 个百分点**，按对话配对抽样的 95% 区间为 **−0.67 到 +0.30 个百分点**。固定查询和路由时，官方结构切分将条件改写的测试 Hit@5 从 **55.69%** 提高到 **57.83%**。报告中的延迟和答案质量评估基于原分块。

- [课程报告 PDF](output/pdf/conditional_query_rewriting_report.pdf)
- [分块对照](results/reported/benchmark/structure/test_summary.json)和[官方结构分组结果](results/reported/benchmark/structure/test_breakdown.json)
- [验证集汇总](results/reported/benchmark/structure/validation_summary.json)和[原测试实验方案](results/reported/benchmark/held_out/frozen_protocol.json)

## 可选实验：对话历史证据检索

在相同的官方结构段落上，BM25 可以根据历史检索位置给候选段落重新排序。只用系统自身检索反馈时，官方测试集 Hit@5 为 60.30%；使用此前人工回答时为 68.97%。两项实验均为零改写。运行命令、冻结配置和逐轮排名校验见 [历史证据检索实验](history_bm25/README.md)。

## 本地演示

用 Python 3.9 或更高版本，在仓库根目录运行：

```bash
python3 demo.py --offline
```

打开 [校园问答演示](http://127.0.0.1:8765/)。离线模式使用仓库自带的模拟校园手册，可查看追问如何改变检索查询和证据。打开 [MultiDoc2Dial 汇总](http://127.0.0.1:8765/dataset) 可查看原分块的五种查询方法。该页面优先显示本机生成的汇总，首次运行则读取仓库附带的 4B 汇总。上方报告与 JSON 是官方结构切分的结果。

连接本地模型时可以用 `python3 demo.py --base-url http://127.0.0.1:18771/v1 --model Qwen3-4B-Instruct-2507-Q4_K_M`。模型服务需要兼容 `/v1/chat/completions`。环境变量 `RAG_BASE_URL`、`RAG_MODEL`、`RAG_API_KEY` 可用于配置演示服务。按需生成英文逐轮样例的方法：

```bash
python3 multidoc_eval.py --dialogues 30 --seed 42 \
  --base-url http://127.0.0.1:18771/v1 --model Qwen3-4B-Instruct-2507-Q4_K_M
```

结果存到 `data/multidoc_results.json`，在 [MultiDoc2Dial 对话样例](http://127.0.0.1:8765/dataset#pilot) 中查看。

## 复现检索实验

脚本使用 Python 3.9+ 标准库。基准实验使用支持 `/tokenize` 的本地 llama.cpp 服务。报告记录的是 llama.cpp b9938 和 Qwen3-4B-Instruct-2507 的 Q4_K_M 量化版本。下面的 `runtime/` 是用来放本机权重的目录，[历史权重校验值](results/weights.sha256)供复现实验时核对。

在一个终端启动模型服务：

```bash
llama-server -m runtime/qwen3-4b-instruct-2507-q4_k_m.gguf \
  --alias Qwen3-4B-Instruct-2507-Q4_K_M --host 127.0.0.1 --port 18771 \
  -np 8 -c 32768 -cb --cache-ram 256 -ngl all --fit off
```

在另一个终端运行：

```bash
export RAG_LLAMA_SERVER="$(command -v llama-server)"
python3 multidoc_data.py
python3 run_validation.py --port 18771 --skip-pilot-verification
python3 experiment2.py route --port 18771
python3 test_experiments.py freeze
python3 benchmark.py --split test --base-url http://127.0.0.1:18771/v1 \
  --model Qwen3-4B-Instruct-2507-Q4_K_M
python3 analyze_benchmark.py test
python3 test_experiments.py route
python3 compare_chunking.py --split validation
python3 compare_chunking.py --split test
```

首次运行下载并校验官方 MultiDoc2Dial 压缩包，也可以将[官方压缩包](https://doc2dial.github.io/multidoc2dial/file/multidoc2dial.zip)预先放入 `.runtime/multidoc/multidoc2dial.zip`。先在约 100 词的原索引上生成逐轮查询，再用同一查询和路由在两种分块下配对评分。改写缓存记录在 `.runtime/multidoc/`，本机复跑的结果写入 `data/benchmark/`。`results/reported/` 是报告使用的历史汇总。

| 入口 | 用途 |
| --- | --- |
| `run_validation.py`、`benchmark.py` | 生成验证集和测试集的查询及排名 |
| `experiment2.py` | 选择门控、运行历史消融或测量延迟 |
| `test_experiments.py` | 冻结测试方案、回放门控、生成盲评材料与统计答案得分 |
| `compare_chunking.py`、`summarize_structure.py` | 对比两种分块，汇总官方结构的分组、置信区间和历史消融 |
| `compare_pilot.py`、`pilot_answers.py` | 用原 30 段开发样例复放 1.5B 与 4B 对比，需要已有的逐轮试验记录 |
| `review_blind.py` | 查看并记录答案盲评 |

重算报告用的官方结构消融时，先运行 `python3 experiment2.py ablation --port 18771`，再运行 `python3 summarize_structure.py`。生成盲评材料用 `python3 test_experiments.py answers`。`run_*.sh` 是带显存检查的 Linux/NVIDIA 启动脚本，提供 `RAG_PYTHON`、`RAG_LLAMA_SERVER`、`RAG_GPU_INDEX` 和 `RAG_PORT` 配置。启动脚本使用仓库记录的模型文件路径和校验值。

## 构建报告

LaTeX 源文件在 [report/](report/)，绘图脚本从已发布的实验汇总生成图表。

1. 从 [CVPR 2026 author kit](https://github.com/cvpr-org/author-kit/tree/12909ae) 取出 `cvpr.sty` 和 `ieeenat_fullname.bst`，放到 `report/`。
2. 在已有 Matplotlib 和 Tectonic 的环境中运行：

```bash
python3 report/build_assets.py
cd report
tectonic -X compile report.tex
```

## 数据和工具来源

- MultiDoc2Dial，Song Feng、Siva Sankalp Patel、Hui Wan 和 Sachindra Joshi，EMNLP 2021。[项目页](https://doc2dial.github.io/multidoc2dial/) · [论文](https://aclanthology.org/2021.emnlp-main.498/) · [数据卡](https://huggingface.co/datasets/IBM/multidoc2dial)
- 官方结构切分依据数据作者发布的处理逻辑。[预处理代码归档](https://github.com/wyu-du/multidoc2dial/blob/ceb4eaaabf784a8a4a916e912776b1d030804bb4/scripts/data_preprocessor.py#L26-L64)
- [Qwen3-4B-Instruct-2507 模型卡](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)及 [llama.cpp](https://github.com/ggml-org/llama.cpp)
