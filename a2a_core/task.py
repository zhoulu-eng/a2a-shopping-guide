from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Task(BaseModel):
    task_id: str
    status: str = "created"
    input: Dict[str, Any]
    steps: List[Dict[str, Any]] = Field(default_factory=list)
    artifacts: Dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: Optional[str] = None

    def mark_running(self) -> None:
        self.status = "running"
        self.updated_at = utc_now_iso()

    def mark_completed(self) -> None:
        self.status = "completed"
        self.updated_at = utc_now_iso()

    def mark_failed(self, error: str) -> None:
        self.status = "failed"
        self.updated_at = utc_now_iso()
        self.steps.append(
            {
                "step": "error",
                "status": "failed",
                "error": error,
                "timestamp": self.updated_at,
            }
        )

    def add_step(self, agent_name: str, status: str, detail: Dict[str, Any]) -> None:
        timestamp = utc_now_iso()
        self.steps.append(
            {
                "agent": agent_name,
                "status": status,
                "detail": detail,
                "timestamp": timestamp,
            }
        )
        self.updated_at = timestamp

    def add_artifact(self, name: str, artifact_ref: Any) -> None:
        self.artifacts[name] = artifact_ref
        self.updated_at = utc_now_iso()
