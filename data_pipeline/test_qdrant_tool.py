from tools.embedding_provider import get_embedding_provider
from tools.qdrant_tool import QdrantTool


def main():
    provider = get_embedding_provider()
    qdrant = QdrantTool()

    print("Provider:", provider.__class__.__name__)
    print("Collection:", qdrant.collection_name)
    print("Vector size:", qdrant.vector_size)
    print("Qdrant mode:", qdrant.qdrant_mode)

    products = [
        {
            "product_id": "P001",
            "product_title": "Waterproof Bluetooth Shower Speaker",
            "product_description": "Portable wireless speaker for shower and outdoor use.",
            "product_brand": "SoundMax",
            "product_color": "Black",
        },
        {
            "product_id": "P002",
            "product_title": "Lightweight Running Shoes for Women",
            "product_description": "Comfortable breathable running shoes for daily workout.",
            "product_brand": "RunPro",
            "product_color": "White",
        },
        {
            "product_id": "P003",
            "product_title": "Stainless Steel Water Bottle",
            "product_description": "Insulated bottle keeps drinks cold or hot.",
            "product_brand": "HydroPlus",
            "product_color": "Blue",
        },
    ]

    texts = [
        " ".join([
            p["product_title"],
            p["product_description"],
            p["product_brand"],
            p["product_color"],
        ])
        for p in products
    ]

    vectors = provider.embed_texts(texts, text_type="document")

    qdrant.create_collection(recreate=True)

    qdrant.upsert_points(
        ids=[1, 2, 3],
        vectors=vectors,
        payloads=products,
    )

    print("Point count:", qdrant.count())

    query = "waterproof bluetooth speaker for shower"
    query_vector = provider.embed_text(query, text_type="query")

    results = qdrant.search(query_vector=query_vector, top_k=3)

    print("")
    print("Search query:", query)
    print("Search results:")

    for idx, item in enumerate(results, start=1):
        payload = item["payload"]
        print(
            f"{idx}. score={item['score']:.4f}, "
            f"product_id={payload.get('product_id')}, "
            f"title={payload.get('product_title')}"
        )


if __name__ == "__main__":
    main()
