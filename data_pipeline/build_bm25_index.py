from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from tools.bm25_tool import BM25Tool


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PRODUCTS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "esci_us_small"
    / "products.parquet"
)

DEFAULT_INDEX_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bm25_index"
)

DEFAULT_MAX_PRODUCTS = 10000


def safe_print(message: str) -> None:
    print(message, flush=True)


def clean_value(value: Any) -> str:
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass

    text = str(value).strip()

    if text.lower() in {"nan", "none", "null"}:
        return ""

    return text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--products-path",
        type=str,
        default=str(DEFAULT_PRODUCTS_PATH),
        help="Path to products.parquet",
    )

    parser.add_argument(
        "--index-dir",
        type=str,
        default=str(DEFAULT_INDEX_DIR),
        help="Directory to save BM25 index",
    )

    parser.add_argument(
        "--max-products",
        type=int,
        default=DEFAULT_MAX_PRODUCTS,
        help="Max number of products to index. Default is 10000 to match DashScope Qdrant index.",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    start_time = time.time()

    try:
        safe_print("====== BM25 Index Build ======")

        products_path = Path(args.products_path)
        if not products_path.is_absolute():
            products_path = PROJECT_ROOT / products_path

        index_dir = Path(args.index_dir)
        if not index_dir.is_absolute():
            index_dir = PROJECT_ROOT / index_dir

        if args.max_products <= 0:
            raise ValueError("--max-products must be positive")

        if not products_path.exists():
            raise FileNotFoundError(f"products.parquet not found: {products_path}")

        safe_print(f"[Data] Reading products: {products_path}")
        df = pd.read_parquet(products_path)

        if len(df) == 0:
            raise RuntimeError("products.parquet is empty")

        safe_print(f"[Data] Total products in file: {len(df)}")

        df = df.head(args.max_products).copy()
        df = df.reset_index(drop=True)

        # 关键：DashScope Qdrant 索引使用 start_idx + offset 作为 point id。
        # 所以这里显式设置 qdrant_point_id = 0..9999，保证 BM25 和向量召回在同一批商品上对齐。
        df["qdrant_point_id"] = df.index.astype(int)

        safe_print(f"[Data] Products selected for BM25 indexing: {len(df)}")

        required_columns = [
            "qdrant_point_id",
            "product_id",
            "product_title",
            "product_brand",
            "product_color",
            "product_bullet_point",
            "product_description",
            "product_text",
        ]

        existing_columns = [col for col in required_columns if col in df.columns]

        if "product_id" not in existing_columns:
            raise RuntimeError("Missing required column: product_id")

        if "product_text" not in existing_columns and "product_title" not in existing_columns:
            raise RuntimeError("Need product_text or product_title to build BM25 index")

        df_for_index = df[existing_columns].copy()

        safe_print(f"[Data] Columns used: {existing_columns}")

        safe_print("[Build] Building BM25 index")
        bm25_tool = BM25Tool.build_from_products(df_for_index)

        safe_print("[Save] Saving BM25 index")
        index_path = bm25_tool.save(index_dir)

        elapsed = time.time() - start_time

        sample_titles = []
        if "product_title" in df_for_index.columns:
            sample_titles = [
                clean_value(title)
                for title in df_for_index["product_title"].head(3).tolist()
            ]

        safe_print("====== BM25 Build Finished ======")
        safe_print("[Result] status=success")
        safe_print(f"[Result] indexed_products={bm25_tool.count()}")
        safe_print(f"[Result] save_dir={index_dir}")
        safe_print(f"[Result] index_path={index_path}")
        safe_print(f"[Result] elapsed_sec={elapsed:.2f}")
        safe_print("[Result] sample_product_titles:")
        for idx, title in enumerate(sample_titles, start=1):
            safe_print(f"  {idx}. {title}")

        return 0

    except Exception as e:
        safe_print("====== BM25 Build Failed ======")
        safe_print(f"[Error] type={type(e).__name__}")
        safe_print(f"[Error] message={e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
