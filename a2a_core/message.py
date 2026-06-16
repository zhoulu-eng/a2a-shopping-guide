from pydantic import BaseModel, Field
from typing import Dict, Any
from datetime import datetime, timezone


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Message(BaseModel):
    sender: str
    receiver: str
    task_id: str
    content: Dict[str, Any]
    timestamp: str = Field(default_factory=utc_now_iso)
