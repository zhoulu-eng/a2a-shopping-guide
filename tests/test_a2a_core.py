"""
Unit tests for a2a_core (A2A 协议核心对象)

覆盖：
- Task 状态流转
- Message 时间戳
- Artifact 创建
- AgentCard skills
- AgentRegistry 注册与发现
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from a2a_core.agent_card import AgentCard, AgentSkill
from a2a_core.artifact import Artifact
from a2a_core.message import Message
from a2a_core.registry import AgentRegistry
from a2a_core.task import Task


# ===============================
# Task
# ===============================
class TestTask:
    def test_task_creation_default_status(self):
        task = Task(task_id="t1", input={"query": "shoes"})
        assert task.task_id == "t1"
        assert task.status == "created"
        assert task.steps == []

    def test_mark_running(self):
        task = Task(task_id="t1", input={})
        task.mark_running()
        assert task.status == "running"
        assert task.updated_at is not None

    def test_mark_completed(self):
        task = Task(task_id="t1", input={})
        task.mark_completed()
        assert task.status == "completed"

    def test_mark_failed_records_step(self):
        task = Task(task_id="t1", input={})
        task.mark_failed("something broke")
        assert task.status == "failed"
        assert len(task.steps) == 1
        assert task.steps[0]["error"] == "something broke"

    def test_add_step_appends(self):
        task = Task(task_id="t1", input={})
        task.add_step("intent_agent", "done", {"intent": "product_search"})
        assert len(task.steps) == 1
        assert task.steps[0]["agent"] == "intent_agent"

    def test_add_artifact(self):
        task = Task(task_id="t1", input={})
        task.add_artifact("retrieval_result", {"results": []})
        assert "retrieval_result" in task.artifacts


# ===============================
# Message
# ===============================
class TestMessage:
    def test_message_fields(self):
        msg = Message(
            sender="coordinator",
            receiver="intent_agent",
            task_id="t1",
            content={"query": "shoes"},
        )
        assert msg.sender == "coordinator"
        assert msg.receiver == "intent_agent"
        assert msg.task_id == "t1"
        assert msg.content == {"query": "shoes"}
        assert msg.timestamp is not None


# ===============================
# Artifact
# ===============================
class TestArtifact:
    def test_artifact_creation(self):
        art = Artifact(
            name="ranking_result",
            task_id="t1",
            data={"results": []},
            created_by="ranking_agent",
        )
        assert art.name == "ranking_result"
        assert art.task_id == "t1"
        assert art.data == {"results": []}
        assert art.created_by == "ranking_agent"
        assert art.created_at is not None


# ===============================
# AgentCard / AgentSkill
# ===============================
class TestAgentCard:
    def test_card_with_skills(self):
        card = AgentCard(
            name="intent_agent",
            description="Parse user intent",
            skills=[
                AgentSkill(name="parse_query", description="Extract intent"),
            ],
            input_schema={"type": "object"},
            output_schema={"type": "object"},
        )
        assert card.name == "intent_agent"
        assert len(card.skills) == 1
        assert card.skills[0].name == "parse_query"
        assert card.endpoint is None


# ===============================
# AgentRegistry
# ===============================
class TestAgentRegistry:
    def test_register_and_get(self):
        registry = AgentRegistry()
        card = AgentCard(
            name="intent_agent",
            description="intent",
            skills=[],
            input_schema={},
            output_schema={},
        )
        registry.register(card)
        assert registry.has_agent("intent_agent")
        assert registry.get("intent_agent").name == "intent_agent"

    def test_get_missing_raises(self):
        registry = AgentRegistry()
        try:
            registry.get("not_exist")
            assert False, "expected KeyError"
        except KeyError:
            pass

    def test_list_agent_names(self):
        registry = AgentRegistry()
        for n in ["a", "b", "c"]:
            registry.register(
                AgentCard(
                    name=n,
                    description="",
                    skills=[],
                    input_schema={},
                    output_schema={},
                )
            )
        assert sorted(registry.list_agent_names()) == ["a", "b", "c"]
        assert len(registry.list_agents()) == 3
