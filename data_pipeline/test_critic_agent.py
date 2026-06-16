from tools.embedding_provider import get_embedding_provider
from tools.qdrant_tool import QdrantTool
from tools.ranking_tools import rerank_candidates
from agents.critic_agent.critic_agent import CriticAgent


def run(query: str):
    print("\n" + "=" * 90)
    print("QUERY:", query)

    provider = get_embedding_provider()
    qdrant = QdrantTool()
    critic = CriticAgent()

    qvec = provider.embed_text(query, text_type="query")
    results = qdrant.search(qvec, top_k=10)

    ranked = rerank_candidates(query, results, top_k=5)

    print("\n[1] RANKED RESULTS")
    for i, r in enumerate(ranked, 1):
        print(f"{i}. {r['payload'].get('product_title')}")

    critique = critic.run(query, ranked)

    print("\n[2] CRITIC RESULT")
    print("Overall:", critique["overall_status"])
    print("Warn count:", critique["warn_count"])
    print("Need clarification:", critique["need_clarification"])

    for r in critique["reviews"]:
        if r["status"] == "warn":
            print("\n⚠️ WARNING ITEM:")
            print("Title:", r["product_title"])
            print("Issues:", r["issues"])


if __name__ == "__main__":
    run("waterproof bluetooth shower speaker")
    run("lawn mower tire replacement")
    run("running shoes women lightweight")
