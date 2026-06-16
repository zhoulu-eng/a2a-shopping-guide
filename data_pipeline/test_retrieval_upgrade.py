from tools.embedding_provider import get_embedding_provider
from tools.qdrant_tool import QdrantTool


def search(query: str):
    provider = get_embedding_provider()
    qdrant = QdrantTool()

    print("\n==============================")
    print("QUERY:", query)

    vec = provider.embed_text(query, text_type="query")
    results = qdrant.search(vec, top_k=5)

    for i, r in enumerate(results, 1):
        p = r["payload"]
        print(f"\nRank {i}")
        print("Score:", round(r["score"], 4))
        print("Title:", p.get("product_title"))
        print("Brand:", p.get("product_brand"))


if __name__ == "__main__":
    search("lawn mower tire replacement")
    search("waterproof bluetooth shower speaker")
    search("running shoes women lightweight")
