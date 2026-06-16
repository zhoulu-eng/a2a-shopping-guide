# 智购搜导：基于 A2A 的电商智能导购与商品搜索多智能体系统

## 1. 项目简介

本项目是一个基于 A2A（Agent-to-Agent）思想设计的多智能体电商导购系统，面向 Amazon ESCI / Shopping Queries Dataset。

系统不只是传统 RAG 或搜索引擎，而是一个完整的 **多 Agent 协作决策系统**，用于模拟真实电商搜索推荐链路。

核心目标：

- 理解用户购物意图
- 生成查询扩展（Query Rewrite）
- 基于向量召回商品
- 可解释排序与重排
- 多 Agent 协作决策
- 推荐结果审查与纠错
- 离线评估检索与排序质量

---

## 2. 系统架构（A2A Flow）

用户 Query
↓
Coordinator Agent（任务编排）
↓
Intent Agent（意图解析 + query rewrite）
↓
Retrieval Agent（向量召回 / BM25 fallback）
↓
Ranking Agent（特征重排 + 可解释排序）
↓
Critic Agent（事实审查 / 幻觉检测）
↓
Guide Agent（最终导购回答生成）

---

## 3. A2A 核心对象

本项目实现简化版 A2A 协议：

- AgentCard：描述 Agent 能力与输入输出
- Task：状态流转任务
- Message：Agent 间通信
- Artifact：中间产物（JSON / MD）
- Registry：Agent 注册与发现

---

## 4. 数据集

- Amazon ESCI / Shopping Queries Dataset
- English US small_version

字段包括：

- query
- product_title
- product_description
- product_bullet_point
- product_brand
- esci_label（仅用于离线评估）

⚠️ 注意：ESCI label 不可用于在线排序特征（防止数据泄漏）

---

## 5. 技术架构

- Python
- Qdrant（向量数据库）
- DashScope text-embedding-v4
- SQLite FTS5（baseline）
- Streamlit（UI）
- Pydantic（结构化输出）

---

## 6. Embedding 设计

支持可插拔 Provider：

- DashScopeEmbeddingProvider（主）
- OpenAIEmbeddingProvider（扩展）
- SiliconFlowEmbeddingProvider（扩展）

---

## 7. 检索与排序

- Vector Retrieval（主路径）
- BM25 / FTS5（fallback）
- Ranking features（可解释）
- Critic Agent 进行事实审查

---

## 8. 评估指标

- Recall@K
- Precision@K
- MRR@K
- NDCG@K

ESCI label 映射：

E=3, S=2, C=1, I=0

---

## 9. 项目亮点（面试用）

- A2A 多智能体协作系统
- Query rewrite + retrieval + ranking 全链路
- 可解释推荐系统
- Critic Agent 防幻觉机制
- 支持 vector + BM25 hybrid retrieval
- 完整离线评估体系

---

## 10. 后续扩展

- Docker Compose
- FastAPI 服务化
- 多轮对话导购 Agent
- RAG + Knowledge Graph 融合
- Re-ranking model fine-tune