from pydantic import BaseModel, Field
from typing import Any, Dict
from datetime import datetime, timezone


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Artifact(BaseModel):
    name: str
    task_id: str
    data: Dict[str, Any]
    created_by: str
    created_at: str = Field(default_factory=utc_now_iso)
