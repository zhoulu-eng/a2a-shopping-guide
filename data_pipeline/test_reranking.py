from tools.embedding_provider import get_embedding_provider
from tools.qdrant_tool import QdrantTool
from tools.ranking_tools import rerank_candidates, explain_ranking


def run(query: str):
    print("\n" + "="*80)
    print("QUERY:", query)

    provider = get_embedding_provider()
    qdrant = QdrantTool()

    qvec = provider.embed_text(query, text_type="query")
    raw_results = qdrant.search(qvec, top_k=10)

    print("\n[1] RAW QDRANT TOP 5")
    for i, r in enumerate(raw_results[:5], 1):
        print(f"{i}. {r['payload'].get('product_title')}")

    reranked = rerank_candidates(query, raw_results, top_k=5)

    print("\n[2] RERANKED TOP 5")
    for i, r in enumerate(reranked, 1):
        info = explain_ranking(r)
        print(f"{i}. {info['title']}")
        print(f"   score={info['final_score']:.4f}, "
              f"title_overlap={info['title_overlap']:.2f}, "
              f"vector={info['vector_score']:.4f}")


if __name__ == "__main__":
    run("lawn mower tire replacement")
    run("waterproof bluetooth shower speaker")
    run("running shoes women lightweight")
