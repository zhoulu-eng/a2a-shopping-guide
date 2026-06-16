"""
智购搜导 · Streamlit 前端

启动：
    streamlit run app/streamlit_app.py

依赖：
    pip install streamlit
    并且已经构建好 Qdrant 索引（data_pipeline/build_qdrant_index_dashscope.py）

设计：
    - 顶栏：项目标题 + 当前 embedding provider / collection
    - 左栏：query 输入、参数、运行按钮
    - 主区上半：最终导购回答（Markdown 渲染）
    - 主区下半：A2A trace 时间线（可展开每个阶段详情）
    - 侧栏：可加载的示例 task trace
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

# 让项目根目录可被 import
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")


# ===============================
# 页面配置
# ===============================
st.set_page_config(
    page_title="智购搜导 · A2A Shopping Guide",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ===============================
# 顶栏
# ===============================
def render_header() -> None:
    st.title("🛒 智购搜导 · A2A Shopping Guide")
    st.caption(
        "多智能体电商导购系统 · "
        "Intent → Planner → Retrieval → Ranking → Critic → Guide"
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            "Embedding Provider",
            os.getenv("EMBEDDING_PROVIDER", "unknown"),
        )
    with col2:
        st.metric(
            "Embedding Model",
            os.getenv("EMBEDDING_MODEL", "unknown"),
        )
    with col3:
        st.metric(
            "Qdrant Collection",
            os.getenv("QDRANT_COLLECTION", "unknown"),
        )

    st.divider()


# ===============================
# 侧栏：示例 task trace 加载
# ===============================
SAMPLE_QUERIES = [
    "iPhone 12 phone case",
    "wireless bluetooth speaker for home",
    "running shoes for women size 8",
    "car tires for Honda Civic",
    "french press coffee maker",
]


def render_sidebar() -> Optional[Dict[str, Any]]:
    """渲染侧栏并返回选中的样本 task（如果有）。"""
    with st.sidebar:
        st.header("📦 示例 task trace")

        if "loaded_sample" not in st.session_state:
            st.session_state.loaded_sample = None

        sample_dirs = sorted(
            d for d in (PROJECT_ROOT / "artifacts").iterdir()
            if d.is_dir() and not d.name.startswith(".")
        )

        if not sample_dirs:
            st.info("artifacts/ 下暂无 task trace。运行主链路后会生成。")
            return None

        sample_options = ["(不使用)"] + [d.name[:8] + "..." for d in sample_dirs]
        selected = st.selectbox(
            "选择一个已记录的 task",
            options=sample_options,
            index=0,
        )

        if selected != "(不使用)":
            idx = sample_options.index(selected) - 1
            chosen_dir = sample_dirs[idx]

            if st.button("加载该 trace"):
                st.session_state.loaded_sample = _load_sample_trace(chosen_dir)
                st.success(f"已加载 {chosen_dir.name[:8]} 的 trace")

        st.divider()
        st.subheader("💡 示例 query")
        for q in SAMPLE_QUERIES:
            st.code(q, language="text")

        st.divider()
        st.caption(
            "本系统基于 Amazon ESCI / Shopping Queries Dataset (US small)。\n"
            "ESCI label 仅用于离线评估，不进入在线排序特征。"
        )

    return st.session_state.get("loaded_sample")


def _load_sample_trace(task_dir: Path) -> Optional[Dict[str, Any]]:
    """从 artifacts/<task_id>/ 加载已记录的 trace。

    兼容两种 task_trace.json 格式：
    1. 新版：直接是 Task 对象，keys=[task_id, status, input, steps, ...]
    2. 旧版（ArtifactStore.save_json 写入）：外层包裹 {task_id, name, timestamp, data: {...}}
    """
    final_answer_path = task_dir / "final_answer.md"
    task_trace_path = task_dir / "task_trace.json"

    if not (final_answer_path.exists() and task_trace_path.exists()):
        return None

    try:
        with task_trace_path.open("r", encoding="utf-8") as f:
            task_trace = json.load(f)
        final_answer = final_answer_path.read_text(encoding="utf-8")
    except Exception as exc:
        st.error(f"加载 trace 失败：{exc}")
        return None

    # 兼容旧版 ArtifactStore 包裹格式
    if "data" in task_trace and isinstance(task_trace.get("data"), dict):
        inner = task_trace["data"]
        trace_id = task_trace.get("task_id", task_dir.name)
        steps = inner.get("steps", [])
    else:
        trace_id = task_trace.get("task_id", task_dir.name)
        steps = task_trace.get("steps", [])

    # 同时尝试从 input 中提取原始 query
    query = ""
    input_data = task_trace.get("input") or (task_trace.get("data") or {}).get("input")
    if isinstance(input_data, dict):
        query = input_data.get("query", "")

    return {
        "task_id": trace_id,
        "query": query,
        "final_answer": final_answer,
        "trace": steps,
        "artifacts_path": str(task_dir),
    }


# ===============================
# 主区：搜索 + 渲染
# ===============================
def run_query(query: str) -> Optional[Dict[str, Any]]:
    """调用 CoordinatorAgent 跑单条 query。"""
    try:
        from agents.coordinator_agent.coordinator_agent import CoordinatorAgent
    except ImportError as exc:
        st.error(
            f"无法导入 CoordinatorAgent：{exc}\n\n"
            "请确认：\n"
            "1. 已 `pip install -r requirements.txt`\n"
            "2. 已构建 Qdrant 索引（`python data_pipeline/build_qdrant_index_dashscope.py`）\n"
            "3. .env 中已配置 DASHSCOPE_API_KEY"
        )
        return None

    with st.spinner(f"正在跑 A2A pipeline：{query}"):
        try:
            coordinator = CoordinatorAgent()
            result = coordinator.run(query)
            return result
        except Exception as exc:
            st.error(f"运行失败：{exc}")
            return None


def render_final_answer(answer: str) -> None:
    """渲染最终导购回答。"""
    st.subheader("📝 导购回答")
    st.markdown(answer)


def render_trace_timeline(trace: List[Dict[str, Any]]) -> None:
    """渲染 A2A trace 时间线 + 每个阶段详情。"""
    st.subheader("🧭 A2A Trace")
    st.caption("点击展开每个阶段的详细输出")

    if not trace:
        st.info("无 trace。")
        return

    for i, step in enumerate(trace, start=1):
        agent_name = step.get("agent", "unknown")
        status = step.get("status", "unknown")
        detail = step.get("detail", {})

        icon = {
            "done": "✅",
            "running": "⏳",
            "failed": "❌",
        }.get(status, "•")

        with st.expander(
            f"{icon} Step {i} · {agent_name}  —  {status}",
            expanded=(agent_name == "guide_agent"),
        ):
            st.json(detail)


# ===============================
# 主流程
# ===============================
def main() -> None:
    render_header()

    # 侧栏：示例 trace
    loaded_sample = render_sidebar()

    # 支持通过 ?sample=<task_id_prefix> URL 参数自动加载历史 task
    # 用于演示和截图。例：http://localhost:8501/?sample=06821b49
    query_params = st.query_params
    auto_sample = query_params.get("sample")
    if auto_sample and not loaded_sample:
        artifacts_root = PROJECT_ROOT / "artifacts"
        if artifacts_root.exists():
            for d in artifacts_root.iterdir():
                if d.is_dir() and d.name.startswith(str(auto_sample)):
                    loaded_sample = _load_sample_trace(d)
                    if loaded_sample:
                        st.session_state.loaded_sample = loaded_sample
                        st.info(f"📂 已自动加载示例 task `{loaded_sample.get('task_id', '?')[:8]}...`")
                    break

    # 输入区
    st.subheader("🔍 输入查询")
    col_input, col_btn = st.columns([4, 1])

    with col_input:
        default_query = loaded_sample.get("query", "") if loaded_sample else ""
        query = st.text_input(
            "User query",
            value=default_query,
            placeholder="例如：iPhone 12 phone case",
            label_visibility="collapsed",
        )
    with col_btn:
        run_clicked = st.button("🚀 搜索", use_container_width=True, type="primary")

    # 决定展示内容
    result: Optional[Dict[str, Any]] = None
    if run_clicked and query.strip():
        result = run_query(query.strip())
    elif loaded_sample:
        result = loaded_sample
        st.info(f"📂 已加载示例 task `{result.get('task_id', '?')[:8]}...`")

    if not result:
        st.divider()
        st.markdown(
            """
            ### 👋 欢迎使用智购搜导

            - 在左侧选择**示例 task trace**查看历史运行
            - 或在上方输入 query 点击 **🚀 搜索** 跑完整 A2A pipeline
            """
        )
        return

    st.divider()

    # 最终回答
    render_final_answer(result.get("final_answer", ""))

    # Trace 时间线
    st.divider()
    render_trace_timeline(result.get("trace", []))

    # artifacts 路径
    artifacts_path = result.get("artifacts_path")
    if artifacts_path:
        st.divider()
        with st.expander("📁 Artifacts 落盘路径"):
            st.code(artifacts_path, language="text")
            st.caption(
                "该目录包含完整的 intent_parse / retrieval_result / ranking_result "
                "/ critique / planner_*/guide_*/task_trace JSON 文件，可用于 debug 和回放。"
            )


if __name__ == "__main__":
    main()
