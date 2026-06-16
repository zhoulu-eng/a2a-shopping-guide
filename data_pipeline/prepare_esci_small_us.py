import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


RAW_DIR = Path("data/raw/esci")
PROCESSED_DIR = Path("data/processed/esci_us_small")

PRODUCT_PATH = RAW_DIR / "products.parquet"
EXAMPLE_PATH = RAW_DIR / "examples.parquet"

OUTPUT_PAIRS_PATH = PROCESSED_DIR / "query_product_pairs.parquet"
OUTPUT_PRODUCTS_PATH = PROCESSED_DIR / "products.parquet"
OUTPUT_QUERIES_PATH = PROCESSED_DIR / "queries.parquet"
OUTPUT_STATS_PATH = PROCESSED_DIR / "stats.json"


PAIR_FIELDS = [
    "query",
    "query_id",
    "product_id",
    "product_locale",
    "esci_label",
    "split",
    "product_title",
    "product_description",
    "product_bullet_point",
    "product_brand",
    "product_color",
]

PRODUCT_FIELDS = [
    "product_id",
    "product_locale",
    "product_title",
    "product_description",
    "product_bullet_point",
    "product_brand",
    "product_color",
]


def clean_text(value: Any) -> str:
    if pd.isna(value):
        return ""

    text = str(value)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\\n", " ")
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()

    return text


def build_product_text(row: pd.Series) -> str:
    parts = []

    title = clean_text(row.get("product_title"))
    brand = clean_text(row.get("product_brand"))
    color = clean_text(row.get("product_color"))
    bullet = clean_text(row.get("product_bullet_point"))
    description = clean_text(row.get("product_description"))

    if title:
        parts.append(f"Title: {title}")

    if brand:
        parts.append(f"Brand: {brand}")

    if color:
        parts.append(f"Color: {color}")

    if bullet:
        parts.append(f"Bullet Points: {bullet}")

    if description:
        parts.append(f"Description: {description}")

    return " ".join(parts)


def main() -> None:
    print("Loading raw ESCI files...")
    products = pd.read_parquet(PRODUCT_PATH)
    examples = pd.read_parquet(EXAMPLE_PATH)

    print("Raw products shape:", products.shape)
    print("Raw examples shape:", examples.shape)

    print("\nFiltering English US + small_version...")
    examples_us_small = examples[
        (examples["product_locale"] == "us")
        & (examples["small_version"] == 1)
    ].copy()

    products_us = products[products["product_locale"] == "us"].copy()

    print("US small examples shape:", examples_us_small.shape)
    print("US products shape:", products_us.shape)

    print("\nJoining query-product pairs with product fields...")
    merged = examples_us_small.merge(
        products_us,
        on=["product_id", "product_locale"],
        how="left",
        suffixes=("", "_product"),
    )

    missing_title = int(merged["product_title"].isna().sum())
    print("Merged shape:", merged.shape)
    print("Rows missing product_title:", missing_title)

    if missing_title > 0:
        print("Dropping rows with missing product_title...")
        merged = merged[merged["product_title"].notna()].copy()

    query_product_pairs = merged[PAIR_FIELDS].copy()

    print("\nBuilding unique product pool...")
    product_pool = (
        query_product_pairs[PRODUCT_FIELDS]
        .drop_duplicates(subset=["product_id"])
        .reset_index(drop=True)
    )

    product_pool.insert(0, "qdrant_point_id", range(1, len(product_pool) + 1))

    print("Building product_text for embedding...")
    product_pool["product_text"] = product_pool.apply(build_product_text, axis=1)

    empty_product_text = int((product_pool["product_text"].str.len() == 0).sum())
    print("Unique products:", len(product_pool))
    print("Empty product_text count:", empty_product_text)

    print("\nBuilding unique query table...")
    queries = (
        query_product_pairs[["query_id", "query", "split"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    print("Unique query rows:", len(queries))

    stats = {
        "raw_products_shape": list(products.shape),
        "raw_examples_shape": list(examples.shape),
        "us_small_examples_shape": list(examples_us_small.shape),
        "us_products_shape": list(products_us.shape),
        "query_product_pairs_shape": list(query_product_pairs.shape),
        "unique_products": int(product_pool["product_id"].nunique()),
        "unique_queries": int(query_product_pairs["query_id"].nunique()),
        "split_distribution": query_product_pairs["split"].value_counts().to_dict(),
        "esci_label_distribution": query_product_pairs["esci_label"].value_counts().to_dict(),
        "missing_values": {
            col: int(query_product_pairs[col].isna().sum())
            for col in query_product_pairs.columns
        },
        "empty_product_text_count": empty_product_text,
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("\nSaving processed files...")
    query_product_pairs.to_parquet(OUTPUT_PAIRS_PATH, index=False)
    product_pool.to_parquet(OUTPUT_PRODUCTS_PATH, index=False)
    queries.to_parquet(OUTPUT_QUERIES_PATH, index=False)

    with open(OUTPUT_STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("\nDone.")
    print("Saved:", OUTPUT_PAIRS_PATH)
    print("Saved:", OUTPUT_PRODUCTS_PATH)
    print("Saved:", OUTPUT_QUERIES_PATH)
    print("Saved:", OUTPUT_STATS_PATH)

    print("\nStats summary:")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()