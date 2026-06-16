import pandas as pd
from collections import Counter

PRODUCT_PATH = "data/raw/esci/products.parquet"
EXAMPLE_PATH = "data/raw/esci/examples.parquet"


def print_section(title: str):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main():
    print_section("Loading ESCI data")

    products = pd.read_parquet(PRODUCT_PATH)
    examples = pd.read_parquet(EXAMPLE_PATH)

    print("Products shape:", products.shape)
    print("Examples shape:", examples.shape)

    print_section("Locale distribution in examples")
    print(examples["product_locale"].value_counts())

    print_section("Small version distribution")
    print(examples["small_version"].value_counts())

    print_section("Filter: English US + small_version")
    examples_us_small = examples[
        (examples["product_locale"] == "us") &
        (examples["small_version"] == 1)
    ].copy()

    print("US small examples shape:", examples_us_small.shape)

    print_section("Split distribution")
    print(examples_us_small["split"].value_counts())

    print_section("ESCI label distribution")
    print(examples_us_small["esci_label"].value_counts())

    print_section("Unique counts")
    print("Unique queries:", examples_us_small["query_id"].nunique())
    print("Unique products in examples:", examples_us_small["product_id"].nunique())

    print_section("Filter products: English US")
    products_us = products[products["product_locale"] == "us"].copy()
    print("US products shape:", products_us.shape)
    print("Unique US products:", products_us["product_id"].nunique())

    print_section("Join examples with products")
    merged = examples_us_small.merge(
        products_us,
        on=["product_id", "product_locale"],
        how="left",
        suffixes=("", "_product")
    )

    print("Merged shape:", merged.shape)
    print("Rows missing product_title:", merged["product_title"].isna().sum())

    print_section("Missing values in merged MVP fields")
    mvp_fields = [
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

    print(merged[mvp_fields].isna().sum().sort_values(ascending=False))

    print_section("Sample merged rows")
    print(
        merged[mvp_fields]
        .head(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
