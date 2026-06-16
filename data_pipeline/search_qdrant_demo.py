from tools.embedding_provider import get_embedding_provider
from tools.qdrant_tool import QdrantTool


def print_result(rank: int, item: dict) -> None:
    payload = item["payload"]

    print("=" * 100)
    print(f"Rank: {rank}")
    print(f"Score: {item['score']:.4f}")
    print(f"Product ID: {payload.get('product_id')}")
    print(f"Title: {payload.get('product_title')}")
    print(f"Brand: {payload.get('product_brand')}")
    print(f"Color: {payload.get('product_color')}")

    bullet = payload.get("product_bullet_point", "")
    description = payload.get("product_description", "")

    if bullet:
        print("Bullet:", bullet[:300].replace("\n", " "))

    if description:
        print("Description:", description[:300].replace("\n", " "))


def main() -> None:
    provider = get_embedding_provider()
    qdrant = QdrantTool()

    print("Provider:", provider.__class__.__name__)
    print("Collection:", qdrant.collection_name)
    print("Point count:", qdrant.count())

    query = "lawnmower tires without rims"
    top_k = 5

    print("\nSearch query:", query)
    print("TopK:", top_k)

    query_vector = provider.embed_text(query, text_type="query")
    results = qdrant.search(query_vector=query_vector, top_k=top_k)

    print("\nSearch results:")
    for rank, item in enumerate(results, start=1):
        print_result(rank, item)


if __name__ == "__main__":
    main()