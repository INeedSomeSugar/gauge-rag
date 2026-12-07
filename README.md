# GaugeRAG

**面向多版本技术文档的可核验 RAG，按查询分配文本与图文检索的重排预算。**

项目以 FastAPI 中文官方文档为知识库。问答先确定版本范围，再检索和装配证据，最终给出带原文定位的回答、追问或拒答。图文检索支持文搜图和图搜文，可通过独立 CLI 运行。

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-334155?style=flat-square)
![FastAPI](https://img.shields.io/badge/API-FastAPI-334155?style=flat-square)
![E5 与 BGE](https://img.shields.io/badge/Text%20retrieval-E5%20%2B%20BGE-334155?style=flat-square)
![CLIP 与 BLIP](https://img.shields.io/badge/Image%20retrieval-CLIP%20%2B%20BLIP-334155?style=flat-square)

## 核心成果

- **文本按需重排。** 用 BM25 与 E5 的召回重合度决定是否调用 BGE。在 41 道可回答开发题上，相对全量重排少调用 **61.0%**，检索链路 P50 从 **7.64 s 降至 98.2 ms**，最终上下文完整证据覆盖均为 **37/41**。
- **图文按需重排。** 用 CLIP 候选的相似度分差决定是否调用 BLIP。Flickr8k 独立测试集上，文搜图 R@1 比同预算随机门控高 **6.56 个百分点**，比全量重排少调用 **49.70%**。
- **版本与引用核验。** 召回前按产品和版本预过滤，回答附带文档、版本与原文字符区间，证据不足时返回拒答。
- **可运行的服务。** FastAPI 和 MCP 共用检索与问答逻辑。服务通过 SSE 返回草稿与核验后的终稿，用 SQLite 缓存向量，并以索引快照支持原子切换。

[实验结果](#实验结果) · [快速开始](#快速开始) · [文档与许可](#文档与许可)

## 演示

![选择版本、提问并核对原文的本地演示](docs/assets/demo.gif)

*演示使用 BM25 检索和抽取式回答。另附真实模型生成草稿和返回核验终稿的录屏。* [DeepSeek SSE 演示](docs/assets/deepseek-streaming-20261102.gif)

## 系统架构

以下是文本 RAG 开启实验门控时的路径。服务默认关闭 BGE 重排，门控对照由评测脚本显式启用。

```mermaid
flowchart TD
    D["多版本文档"] --> I["章节分块 · 索引快照"]
    Q["问题与版本"] --> S{"检索范围可确定？"}
    S -->|需澄清或未收录| A["追问或拒答"]
    S -->|确定| R["版本预过滤 · BM25 与 E5 · RRF"]
    I --> R
    R --> G{"触发按需门控？"}
    G -->|触发| B["BGE Cross-Encoder"]
    G -->|跳过| C["Top-K · 邻块扩展与字符预算"]
    B --> C
    C --> V["生成并核验引用"]
    V --> O["带引用的终稿或拒答"]
```

## 核心实现

| 模块 | 实现与源码入口 |
| --- | --- |
| 文本检索 | BM25 与 `multilingual-e5-small` 各自召回，等权 RRF 融合。实验门控只使用重排前的两路排名，候选至少有两个且两路 Top-5 交集少于 2 个分块时，才用 BGE Cross-Encoder 重排。[检索](app/retrieval.py) · [门控](app/budget_reranking.py) · [BGE](app/cross_encoder.py) |
| 图文检索 | CLIP 在同一向量空间做双向召回。按方向在验证集选定阈值，Top-1 与 Top-2 余弦相似度差低于阈值时，用 BLIP 图文匹配分数重排前 10 个候选。[图文实现](app/multimodal/) · [模型与 CLI](docs/multimodal/README.md) |
| 上下文与引用 | 同章节邻块按字符预算装配。程序按引用编号核对引文和原文字符区间，可再由模型检查证据能否支持结论。流式草稿在核验完成后由终稿替换。[上下文](app/context.py) · [生成与核验](app/generation.py) · [SSE](app/streaming.py) |
| 索引与交付 | SQLite 缓存按模型与推理配置区分。新索引构建完成后一次替换快照，查询期间使用同一个版本的索引。FastAPI、MCP 和 Docker 提供本地入口。[服务](app/service.py) · [向量缓存](app/vector_cache.py) · [MCP](app/mcp_server.py) · [容器验证](docs/CONTAINER_VALIDATION.md) |

## 实验结果

### 文本检索

主对照使用 4 个 FastAPI 版本的 102 份文档快照、2,212 个分块，在本地 CPU 上计时。47 道已审核开发题中有 41 道可回答题参与检索对照。**Top-5 完整证据覆盖**看检索分块能否包含全部标注证据，**最终上下文完整证据覆盖**在邻块扩展和字符预算装配后计算。计时涵盖检索、门控、重排与装配。

| 策略 | Top-5 完整覆盖 | 最终上下文完整覆盖 | BGE 调用 | P50 | P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 不重排 | 35/41 | 35/41 | 0/41 | 60.3 ms | 106.1 ms |
| 全量重排 | 36/41 | 37/41 | 41/41 | 7.64 s | 13.25 s |
| 按需重排 | 37/41 | 37/41 | 16/41 | 98.2 ms | 12.94 s |

被触发的查询仍要承担 CPU 重排成本，P95 只降低约 2.3%。按主题分组的五折内部验证中，按折选阈值的最终完整覆盖为 35/41。[主报告与图表](evaluation/reports/budget-reranking-20261106-complete/analysis/REPORT.md) · [逐题结果](evaluation/reports/budget-reranking-20261106-complete/analysis/CASES.md) · [实验设计](docs/BUDGET_RERANKING_20261106.md) · [复现](evaluation/reports/budget-reranking-20261106-complete/analysis/REPRODUCE.md)

冻结同一门控规则后，用 6 个主题的 12 道新题另做一轮验证。题目经人工确认，沿用同一语料。

| 策略 | Top-5 完整覆盖 | 最终上下文完整覆盖 | BGE 调用 |
| --- | ---: | ---: | ---: |
| 不重排 | 9/12 | 11/12 | 0/12 |
| 全量重排 | 11/12 | 12/12 | 12/12 |
| 按需重排 | 10/12 | 12/12 | 4/12 |

[新主题报告](evaluation/reports/new-topics-20261109/analysis-complete/REPORT.md) · [逐题解释](evaluation/reports/new-topics-20261109/INTERPRETATION.md) · [复现](evaluation/reports/new-topics-20261109/REPRODUCE.md) · [基础召回策略对照](evaluation/reports/corpus-large-v013.summary.md)

### Flickr8k 图文检索

独立测试集含 1,000 张图像和 5,000 条英文描述。R@1 衡量首位候选命中率。每个方向的随机门控与按需门控重排相同数量的查询，全量重排覆盖所有查询。

| 检索方向 | CLIP R@1 | 同预算随机 R@1 | 按需 BLIP R@1 | 全量 BLIP R@1 | 按需调用 BLIP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 文搜图 | 53.64% | 65.42% | 71.98% | 77.46% | 2,515/5,000 |
| 图搜文 | 70.80% | 79.00% | 83.90% | 89.20% | 508/1,000 |

图搜文按需重排比同预算随机门控高 4.90 个百分点，比全量重排少调用 49.20%。全量重排在两个方向都取得了最高 R@1。[完整指标、配对区间与计时](evaluation/multimodal/runs/flickr8k-20261119/RESULTS.md) · [冻结协议](evaluation/multimodal/PROTOCOL.md) · [原始记录与复核](evaluation/multimodal/runs/flickr8k-20261119/README.md)

### 端到端问答

另一次端到端问答评测沿用已审核开发题，使用 E5 + BM25 Hybrid 和 DeepSeek 生成，重排关闭。LLM Judge 评分为完整正确 **36/41**、证据不足拒答 **4/41**，另有 **6/6** 道边界题符合预期的追问或拒答行为。生成与评分使用同款模型，Judge 用 11 份人工评分校准。[答案评测报告](evaluation/reports/answer-judge-20261102.md)

## 快速开始

在仓库根目录使用 Python 3.11+ 运行零密钥演示。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m scripts.serve --demo --bootstrap
```

打开 [本地演示](http://127.0.0.1:8000)。试问“如何配置 CORS？”，再选 `0.115.0` 查看原文和出处。`--demo` 用 HashingEmbedding 构建向量索引，查询走 BM25，回答直接摘录证据。Linux / macOS 可将虚拟环境的解释器路径换成 `.venv/bin/python`。

也可从仓库根目录运行 `docker compose up --build` 启动演示。服务启动后可在 `/docs` 查看 API，环境变量见 [配置模板](.env.example)。

在 PowerShell 设置 `$env:COMPOSE_PROJECT_NAME = 'knowledge-rag-lab'` 后运行 Compose，可沿用原有项目名和数据卷。

## 项目结构

| 路径 | 内容 |
| --- | --- |
| [`app/`](app/) | 文本与图文检索、问答核验、FastAPI 和 MCP |
| [`scripts/`](scripts/) | 启动、语料导入、模型下载和实验复现 |
| [`evaluation/`](evaluation/) | 语料快照、证据标注、评测协议和结果 |
| [`tests/`](tests/) | 检索、核验和接口契约测试 |

## 局限性

- 文本结果主要用于 FastAPI 单领域开发与诊断，新主题验证规模为 12 题，原有 8 道保留测试题尚未运行。[数据卡](evaluation/SUPPORT_DATA_CARD.md)
- 服务按本地单进程设计，语料向量采用线性扫描。大规模索引和多用户负载仍待验证。

## 文档与许可

- **本地接入。** [演示流程](docs/SHOWCASE.md) · [E5 配置](docs/EMBEDDING_V011.md) · [SSE 与 BGE 配置](docs/STREAMING_RERANKING_V012.md) · [MCP 接入](docs/MCP.md) · [兼容 API 示例](.env.aliyun.example) · [Ollama 配置模板](.env.ollama.example)
- **原理与复现。** [检索诊断](docs/RETRIEVAL_DIAGNOSTICS.md) · [上下文装配](docs/CONTEXT_PACKING.md) · [版本故障实验室](docs/VERSION_LAB.md) · [语料扩容](docs/CORPUS_LARGE_V013.md) · [评测说明](evaluation/README.md) · [文档索引](docs/README.md)
- **许可。** 项目源码采用 MIT 许可。FastAPI 中文语料按上游 MIT 许可使用，图文数据与模型来源及使用约定见图文文档。[项目许可](LICENSE) · [语料来源](evaluation/support_corpus_large/manifest.json) · [图文文档](docs/multimodal/README.md)
