from pathlib import Path
from typing import List, Dict, Any

import pandas as pd
from tqdm import tqdm

from tools.embedding_provider import get_embedding_provider
from tools.qdrant_tool import QdrantTool


PROCESSED_DIR = Path("data/processed/esci_us_small")
PRODUCTS_PATH = PROCESSED_DIR / "products.parquet"

DEFAULT_MAX_PRODUCTS = 10_000
DEFAULT_BATCH_SIZE = 128


def build_payload(row: pd.Series) -> Dict[str, Any]:
    return {
        "qdrant_point_id": int(row["qdrant_point_id"]),
        "product_id": str(row["product_id"]),
        "product_locale": str(row["product_locale"]),
        "product_title": "" if pd.isna(row["product_title"]) else str(row["product_title"]),
        "product_description": "" if pd.isna(row["product_description"]) else str(row["product_description"]),
        "product_bullet_point": "" if pd.isna(row["product_bullet_point"]) else str(row["product_bullet_point"]),
        "product_brand": "" if pd.isna(row["product_brand"]) else str(row["product_brand"]),
        "product_color": "" if pd.isna(row["product_color"]) else str(row["product_color"]),
        "product_text": "" if pd.isna(row["product_text"]) else str(row["product_text"]),
    }


def main() -> None:
    print("Loading processed products...")
    products = pd.read_parquet(PRODUCTS_PATH)

    print("Total products:", len(products))

    max_products = min(DEFAULT_MAX_PRODUCTS, len(products))
    products = products.head(max_products).copy()

    print("Indexing products:", len(products))

    provider = get_embedding_provider()
    qdrant = QdrantTool()

    print("Embedding provider:", provider.__class__.__name__)
    print("Qdrant collection:", qdrant.collection_name)
    print("Vector size:", qdrant.vector_size)
    print("Qdrant mode:", qdrant.qdrant_mode)

    print("\nRecreating Qdrant collection...")
    qdrant.create_collection(recreate=True)

    total = len(products)

    for start in tqdm(range(0, total, DEFAULT_BATCH_SIZE), desc="Indexing batches"):
        batch = products.iloc[start:start + DEFAULT_BATCH_SIZE]

        ids: List[int] = batch["qdrant_point_id"].astype(int).tolist()
        texts: List[str] = batch["product_text"].astype(str).tolist()
        payloads: List[Dict[str, Any]] = [
            build_payload(row)
            for _, row in batch.iterrows()
        ]

        vectors = provider.embed_texts(texts, text_type="document")

        qdrant.upsert_points(
            ids=ids,
            vectors=vectors,
            payloads=payloads,
        )

    print("\nDone.")
    print("Qdrant point count:", qdrant.count())
    print("Collection info:", qdrant.get_collection_info())


if __name__ == "__main__":
    main()