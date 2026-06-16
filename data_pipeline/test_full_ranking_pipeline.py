from tools.embedding_provider import get_embedding_provider
from tools.qdrant_tool import QdrantTool
from agents.ranking_agent.ranking_agent import RankingAgent


def run(query: str):
    print("\n" + "="*90)
    print("QUERY:", query)

    provider = get_embedding_provider()
    qdrant = QdrantTool()
    ranker = RankingAgent()

    qvec = provider.embed_text(query, text_type="query")

    retrieval_results = qdrant.search(qvec, top_k=15)

    print("\n[1] RETRIEVAL TOP 5")
    for i, r in enumerate(retrieval_results[:5], 1):
        print(f"{i}. {r['payload'].get('product_title')}")

    ranked = ranker.run(query, retrieval_results, top_k=5)

    print("\n[2] FINAL RANKED TOP 5")
    for item in ranked["ranking_result"]:
        print(f"{item['rank']}. {item['product_title']}")
        print(f"   final_score={item['final_score']:.4f} | vector={item['vector_score']:.4f}")

    return ranked


if __name__ == "__main__":
    run("lawn mower tire replacement")
    run("waterproof bluetooth shower speaker")
    run("running shoes women lightweight")
