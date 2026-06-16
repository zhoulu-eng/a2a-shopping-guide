from pydantic import BaseModel
from typing import List, Dict, Any, Optional


class AgentSkill(BaseModel):
    name: str
    description: str


class AgentCard(BaseModel):
    name: str
    description: str
    version: str = "1.0"
    skills: List[AgentSkill]
    input_schema: Dict[str, Any]
    output_schema: Dict[str, Any]
    endpoint: Optional[str] = None
