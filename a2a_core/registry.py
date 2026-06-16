from typing import Dict, List
from a2a_core.agent_card import AgentCard


class AgentRegistry:
    def __init__(self):
        self._agents: Dict[str, AgentCard] = {}

    def register(self, agent: AgentCard) -> None:
        self._agents[agent.name] = agent

    def get(self, name: str) -> AgentCard:
        if name not in self._agents:
            raise KeyError(f"Agent not found in registry: {name}")
        return self._agents[name]

    def list_agents(self) -> List[AgentCard]:
        return list(self._agents.values())

    def list_agent_names(self) -> List[str]:
        return list(self._agents.keys())

    def has_agent(self, name: str) -> bool:
        return name in self._agents
