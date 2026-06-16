from typing import Dict, Any, List
from a2a_core.task import Task
from a2a_core.message import Message
from a2a_core.artifact import Artifact
from a2a_core.registry import AgentRegistry


class CoordinatorAgent:
    def __init__(self, registry: AgentRegistry):
        self.registry = registry
        self.messages: List[Message] = []
        self.artifacts: Dict[str, Artifact] = {}

    def create_task(self, task_id: str, user_input: Dict[str, Any]) -> Task:
        return Task(
            task_id=task_id,
            input=user_input,
            status="created",
            steps=[]
        )

    def send_message(self, sender: str, receiver: str, task_id: str, content: Dict[str, Any]):
        msg = Message(
            sender=sender,
            receiver=receiver,
            task_id=task_id,
            content=content
        )
        self.messages.append(msg)
        return msg

    def save_artifact(self, name: str, task_id: str, data: Dict[str, Any], created_by: str):
        artifact = Artifact(
            name=name,
            task_id=task_id,
            data=data,
            created_by=created_by
        )
        self.artifacts[name] = artifact
        return artifact

    def run(self, task: Task):
        """
        MVP workflow orchestration:
        Intent → Retrieval → Ranking → Critic → Guide
        """

        task.status = "running"

        # Step 1: Intent Agent (mock call for now)
        intent_msg = self.send_message(
            "coordinator",
            "intent_agent",
            task.task_id,
            task.input
        )

        # Step 2: Retrieval Agent
        retrieval_msg = self.send_message(
            "coordinator",
            "retrieval_agent",
            task.task_id,
            {"intent": "mock_intent"}
        )

        # Step 3: Ranking Agent
        ranking_msg = self.send_message(
            "coordinator",
            "ranking_agent",
            task.task_id,
            {"retrieval": "mock_results"}
        )

        # Step 4: Critic Agent
        critic_msg = self.send_message(
            "coordinator",
            "critic_agent",
            task.task_id,
            {"ranking": "mock_results"}
        )

        # Step 5: Guide Agent
        guide_msg = self.send_message(
            "coordinator",
            "guide_agent",
            task.task_id,
            {"final_input": "mock"}
        )

        task.status = "completed"

        return {
            "task": task,
            "messages": self.messages
        }
