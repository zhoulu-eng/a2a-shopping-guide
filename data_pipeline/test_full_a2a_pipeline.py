from tools.embedding_provider import get_embedding_provider
from tools.qdrant_tool import QdrantTool

from agents.ranking_agent.ranking_agent import RankingAgent
from agents.critic_agent.critic_agent import CriticAgent
from agents.guide_agent.guide_agent import GuideAgent


def run(query: str):
    print("\n" + "=" * 100)
    print("QUERY:", query)

    # 1. Retrieval
    provider = get_embedding_provider()
    qdrant = QdrantTool()

    qvec = provider.embed_text(query, text_type="query")
    retrieval_results = qdrant.search(qvec, top_k=15)

    # 2. Ranking
    ranker = RankingAgent()
    ranked = ranker.run(query, retrieval_results, top_k=5)
    ranking_result = ranked["ranking_result"]

    # 3. Critic
    critic = CriticAgent()
    critique = critic.run(query, ranking_result)

    # 4. Guide
    guide = GuideAgent()
    final = guide.run(query, ranking_result, critique)

    print("\n[FINAL ANSWER]\n")
    print(final["final_answer"])

    print("\n" + "-" * 100)
    print("Pipeline Summary:")
    print("Recommended:", final["recommended_count"])
    print("Risky:", final["risky_count"])
    print("Critic status:", final["critic_status"])


if __name__ == "__main__":
    run("waterproof bluetooth shower speaker")
    run("lawn mower tire replacement")
    run("running shoes women lightweight")
