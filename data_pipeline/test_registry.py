from a2a_core.registry import AgentRegistry
from a2a_core.agent_card import AgentCard, AgentSkill


if __name__ == "__main__":
    registry = AgentRegistry()

    intent_card = AgentCard(
        name="intent_agent",
        description="Parse shopping intent and rewrite query",
        version="1.0",
        skills=[
            AgentSkill(
                name="intent_detection",
                description="Detect user shopping intent"
            ),
            AgentSkill(
                name="query_rewrite",
                description="Rewrite user query for retrieval"
            )
        ],
        input_schema={"query": "string"},
        output_schema={"intent": "object"},
    )

    registry.register(intent_card)

    print("Registered agents:", registry.list_agent_names())
