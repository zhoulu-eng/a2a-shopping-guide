# 智购搜导 · A2A Shopping Guide

> 一个基于 A2A 协议的多智能体电商导购系统，模拟真实搜索推荐链路：意图理解 → 查询扩展 → 向量召回 → 可解释排序 → 事实审查 → 证据化生成。
> 基于 Amazon ESCI / Shopping Queries Dataset (US small, 60 万 query-product 对、48 万商品)。

---

## ✨ 项目亮点

| 维度 | 内容 |
| --- | --- |
| 多智能体协作 | 6 个 Agent (Intent / Planner / Retrieval / Ranking / Critic / Guide) + 自实现 A2A 协议核心对象 |
| 条件分支决策 | PlannerAgent 在 Intent 后 / Retrieval 后 / Critic 后各做一次决策，控制 top_k、是否扩大候选池、是否追问 |
| 检索体系 | DashScope Embedding 向量召回 + BM25 fallback + RRF 融合 + 规则后过滤；离线对比 4 种方法 |
| 可解释排序 | 7 个手工特征 (vector_score / title_overlap / bullet_overlap / …) + 显式权重公式 |
| 防幻觉机制 | Critic Agent = 规则审查 + LLM-as-Judge 双路；LLM 不可用时自动降级到纯规则 |
| 离线评估 | Recall@K / Precision@K / Hit@K / NDCG@K；ESCI label 仅用于评估，不进入在线特征 |
| 可观测性 | 每个 task 自动落盘 intent/retrieval/ranking/critique/guide/task_trace 完整 trace，可回放 |

---

## 🖼️ 演示

### Streamlit 首屏

![streamlit landing](docs/screenshots/streamlit_landing.png)

顶栏展示当前 Embedding Provider / Model / Qdrant Collection。左侧栏列出 5 个示例 query 和 7 个已落盘的 task trace，可一键加载。

### 加载历史 task trace

![streamlit sample loaded](docs/screenshots/streamlit_sample_loaded.png)

从侧栏选择 task trace → 自动加载 `final_answer.md` + `task_trace.json` → 渲染导购回答和 A2A 时间线（7 个 Agent 步骤全部展开）。

### A2A Trace 完整视图

![streamlit trace detail](docs/screenshots/streamlit_trace_detail.png)

每个 Agent 步骤的详细输出（Intent 解析 / Planner 决策 / Retrieval 候选 / Ranking 特征 / Critic 审查 / Guide 证据）都可在 `st.expander` 中展开查看。

---

## 🏗️ 架构

```
                ┌──────────────────────────────────────────────┐
                │           CoordinatorAgent (Registry)         │
                └──────────────────────────────────────────────┘
                                    │
        ┌───────────┬───────────────┼───────────────┬──────────────┐
        ▼           ▼               ▼               ▼              ▼
  IntentAgent  PlannerAgent   RetrievalAgent  RankingAgent  CriticAgent
   (LLM+规则)   (3 次决策)     (Vector/BM25)   (可解释特征)   (规则+LLM Judge)
                                                              │
                                                              ▼
                                                        GuideAgent
                                                       (LLM + 模板兜底)
```

### 完整链路

1. **IntentAgent** — LLM 解析 query（结构化 JSON：category / product_type / 必填词 / 排除词 / query_rewrites）
2. **PlannerAgent（after_intent）** — 决定 `retrieval_top_k`、是否启用 LLM Judge、是否需要澄清
3. **RetrievalAgent** — 用前 3 条 query rewrite 分别向 Qdrant 检索，按 score 去重合并
4. **PlannerAgent（after_retrieval）** — 候选不足时触发扩大候选池重试
5. **RankingAgent** — 7 维特征 + 显式权重公式重排，输出 `ranking_features.json`
6. **CriticAgent** — 规则审查（accessory / category_mismatch / 低覆盖）+ LLM-as-Judge 复核
7. **PlannerAgent（after_critic）** — 决定 answer_mode（正常推荐 / 谨慎推荐 / 无安全候选 / 澄清）
8. **GuideAgent** — 构造候选 evidence pack → LLM 生成基于证据的中文 Markdown 导购回答

---

## 📊 离线评估

> 100 query / 10k 商品子集；ESCI label `E`=3 / `S`=2 / `C`=1 / `I`=0 作为 relevance。

| 方法 | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 | Hit@10 |
| --- | --- | --- | --- | --- | --- |
| dense_dashscope | 0.451 | 0.566 | 0.375 | 0.411 | 0.63 |
| bm25 | 0.383 | 0.467 | 0.289 | 0.316 | 0.55 |
| rrf_fusion | 0.467 | 0.585 | 0.372 | 0.408 | 0.63 |
| rrf_fusion + post_filter | 0.467 | 0.588 | 0.372 | 0.409 | 0.63 |

完整指标见 `artifacts/eval_reports/retrieval_metrics_lightweight.json`。
对比实验见 `artifacts/{candidate_pool,filter,retrieval_compare,index_build}_reports/`。

---

## 🚀 Quick Start

### 1. 准备数据

数据从 [amazon-science/esci-data](https://github.com/amazon-science/esci-data) 下载，仓库中**不包含**原始 parquet（大文件）。

```bash
# 1.1 下载 ESCI small version
mkdir -p data/raw/esci
# 从 https://github.com/amazon-science/esci-data 下载以下文件
#   - examples.parquet
#   - products.parquet
#   - sources.csv
# 放入 data/raw/esci/

# 1.2 切分 US small 子集
python data_pipeline/prepare_esci_small_us.py
```

### 2. 安装依赖

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，至少需要：
#   DASHSCOPE_API_KEY=...            （用于 embedding，可选 openai / local_hash）
#   LLM_PROVIDER=mock                （或 openai / ）
```

### 4. 构建索引

```bash
# 4.1 BM25 索引（可选，用于 baseline & fusion）
python data_pipeline/build_bm25_index.py

# 4.2 Qdrant 向量索引（DashScope v4 / 1024 维 / 10k 商品）
python data_pipeline/build_qdrant_index_dashscope.py
```

### 5. 跑通主链路

```bash
# 5.1 CLI：单个 query
python data_pipeline/test_full_a2a_pipeline.py

# 5.2 离线评估（100 query / 10k 商品）
python data_pipeline/build_lightweight_eval_set.py
python data_pipeline/evaluate_retrieval_metrics_lightweight.py
```

### 6. Streamlit UI

```bash
streamlit run app/streamlit_app.py
```

---

## 🗂️ 项目结构

```
a2a-shopping-guide/
├── a2a_core/                 # A2A 协议核心对象
│   ├── agent_card.py         # AgentCard / AgentSkill
│   ├── artifact.py           # Artifact（中间产物）
│   ├── coordinator_agent.py  # 协议版 Coordinator
│   ├── message.py            # Message（agent-to-agent 消息）
│   ├── registry.py           # AgentRegistry（注册与发现）
│   └── task.py               # Task（状态流转）
│
├── agents/                   # 业务 Agent
│   ├── coordinator_agent/    # 注册中心驱动版 Coordinator（含 Planner 三次决策）
│   ├── intent_agent/         # 意图解析（LLM + 规则兜底）
│   ├── planner_agent/        # 条件分支决策（确定性策略，无 LLM）
│   ├── retrieval_agent/      # 向量召回（多 query rewrite 合并）
│   ├── ranking_agent/        # 可解释重排
│   ├── critic_agent/         # 规则 + LLM Judge 双路审查
│   └── guide_agent/          # 基于证据的导购回答生成
│
├── tools/                    # 通用工具
│   ├── embedding_provider.py # OpenAI / DashScope / LocalHash 可插拔
│   ├── qdrant_tool.py        # Qdrant 封装（local & server 模式）
│   ├── bm25_tool.py          # BM25 baseline
│   ├── fusion_tool.py        # RRF 融合
│   ├── post_filter_tool.py   # 硬约束后过滤
│   ├── query_constraint_tool.py
│   ├── llm_provider.py       # OpenAI / / Mock
│   ├── llm_intent_parser.py  # Intent 用的 LLM 解析器
│   ├── llm_judge_tool.py     # Critic 用的 LLM-as-Judge
│   └── ranking_tools.py      # 排序特征 + 打分公式
│
├── data_pipeline/            # 数据准备、索引构建、离线评估
│   ├── prepare_esci_small_us.py
│   ├── build_bm25_index.py
│   ├── build_qdrant_index_dashscope.py
│   ├── build_lightweight_eval_set.py
│   ├── evaluate_retrieval_metrics_lightweight.py
│   └── compare_*.py          # 多种实验对比脚本
│
├── memory/                   # 任务级 artifact 落盘（可观测性）
│   └── artifact_store.py
│
├── app/                      # 前端入口（Streamlit）
│
├── artifacts/                # 离线报告 + 示例 task trace
│   ├── eval_reports/
│   ├── candidate_pool_reports/
│   ├── filter_compare_reports/
│   ├── retrieval_compare_reports/
│   ├── index_build_reports/
│   └── <task_id>/            # 示例任务 trace
│
├── data/                     # 原始 + 处理后数据（gitignored，仅 .gitkeep 跟踪）
├── docs/                     # 文档与截图
├── tests/                    # 端到端 + 单元测试
└── .github/workflows/        # CI
```

---

## 🔒 数据泄漏原则

> ESCI label 是 ground truth relevance，**严禁**用于：
> - 排序特征（ranking feature）
> - 检索打分（retrieval score）
> - 导购解释（guide explanation）
>
> **允许**：仅用于离线评估（Recall / Precision / NDCG）。

---

## 🛠️ 后续扩展

- [x] Streamlit UI（搜索 + A2A trace 可视化）
- [ ] FastAPI 服务化
- [ ] Docker Compose
- [ ] Reranker 微调
- [ ] 多轮对话导购
- [ ] RAG + Knowledge Graph 融合

---

## 📄 License

本项目为个人作品，仅供学习与面试展示使用。
数据集 [Amazon ESCI](https://github.com/amazon-science/esci-data) 遵循其原始 license。
