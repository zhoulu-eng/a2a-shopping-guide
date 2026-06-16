
"""
Build Qdrant product vector index with DashScope text-embedding-v4.

Project:
?????????????????????????

Stage:
? 1 ????? DashScope Embedding ????????

Important:
- This script will NOT touch the old LocalHash collection.
- Default target collection:
  products_dashscope_v4_1024_10k
- Default max products:
  10000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PRODUCTS_PATH = PROJECT_ROOT / "data" / "processed" / "esci_us_small" / "products.parquet"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "artifacts" / "index_build_reports"

DEFAULT_MAX_PRODUCTS = 10000
DEFAULT_BATCH_SIZE = 16

EXPECTED_PROVIDER = "dashscope"
EXPECTED_MODEL = "text-embedding-v4"
EXPECTED_DIM = 1024
EXPECTED_COLLECTION = "products_dashscope_v4_1024_10k"


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def safe_print(message: str) -> None:
    print(message, flush=True)


def load_env() -> None:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        raise FileNotFoundError(f".env not found: {env_path}")
    load_dotenv(dotenv_path=env_path, override=True)


def get_env_str(key: str, default: Optional[str] = None) -> Optional[str]:
    value = os.getenv(key)
    if value is None or value == "":
        return default
    return value


def get_env_int(key: str, default: int) -> int:
    value = os.getenv(key)
    if value is None or value == "":
        return default
    return int(value)


def validate_env() -> Dict[str, Any]:
    provider = get_env_str("EMBEDDING_PROVIDER")
    model = get_env_str("EMBEDDING_MODEL")
    dim = get_env_int("EMBEDDING_DIM", EXPECTED_DIM)

    qdrant_mode = get_env_str("QDRANT_MODE", "local")
    qdrant_path = get_env_str("QDRANT_PATH", ".qdrant")
    collection = get_env_str("QDRANT_COLLECTION")

    api_key = get_env_str("DASHSCOPE_API_KEY")

    errors: List[str] = []

    if provider != EXPECTED_PROVIDER:
        errors.append(f"EMBEDDING_PROVIDER should be {EXPECTED_PROVIDER}, got {provider}")

    if model != EXPECTED_MODEL:
        errors.append(f"EMBEDDING_MODEL should be {EXPECTED_MODEL}, got {model}")

    if dim != EXPECTED_DIM:
        errors.append(f"EMBEDDING_DIM should be {EXPECTED_DIM}, got {dim}")

    if not api_key:
        errors.append("DASHSCOPE_API_KEY is missing")

    if qdrant_mode != "local":
        errors.append(f"QDRANT_MODE should be local in this stage, got {qdrant_mode}")

    if collection != EXPECTED_COLLECTION:
        errors.append(f"QDRANT_COLLECTION should be {EXPECTED_COLLECTION}, got {collection}")

    if collection and "local_hash" in collection.lower():
        errors.append("Refusing to use a LocalHash collection for DashScope index")

    if errors:
        raise RuntimeError("Environment validation failed:\n" + "\n".join(f"- {e}" for e in errors))

    return {
        "embedding_provider": provider,
        "embedding_model": model,
        "embedding_dim": dim,
        "qdrant_mode": qdrant_mode,
        "qdrant_path": qdrant_path,
        "qdrant_collection": collection,
        "dashscope_api_key_exists": bool(api_key),
    }


def find_first_existing_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for col in candidates:
        if col in df.columns:
            return col
    return None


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


def build_product_text(row: pd.Series, column_map: Dict[str, Optional[str]]) -> str:
    product_text_col = column_map.get("product_text")
    if product_text_col:
        existing_text = clean_value(row.get(product_text_col))
        if existing_text:
            return existing_text

    title = clean_value(row.get(column_map.get("title"))) if column_map.get("title") else ""
    brand = clean_value(row.get(column_map.get("brand"))) if column_map.get("brand") else ""
    color = clean_value(row.get(column_map.get("color"))) if column_map.get("color") else ""
    bullet = clean_value(row.get(column_map.get("bullet"))) if column_map.get("bullet") else ""
    description = clean_value(row.get(column_map.get("description"))) if column_map.get("description") else ""

    parts: List[str] = []

    if title:
        parts.append(f"Title: {title}")
    if brand:
        parts.append(f"Brand: {brand}")
    if color:
        parts.append(f"Color: {color}")
    if bullet:
        parts.append(f"Bullet: {bullet}")
    if description:
        parts.append(f"Description: {description}")

    text = "\n".join(parts).strip()
    if not text:
        text = "unknown product"

    return text


def detect_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    column_map = {
        "product_id": find_first_existing_column(
            df,
            ["product_id", "asin", "product_asin", "id"],
        ),
        "product_text": find_first_existing_column(
            df,
            ["product_text", "text"],
        ),
        "title": find_first_existing_column(
            df,
            ["product_title", "title"],
        ),
        "brand": find_first_existing_column(
            df,
            ["product_brand", "brand"],
        ),
        "color": find_first_existing_column(
            df,
            ["product_color", "color"],
        ),
        "bullet": find_first_existing_column(
            df,
            ["product_bullet_point", "bullet_point", "bullet", "bullets"],
        ),
        "description": find_first_existing_column(
            df,
            ["product_description", "description"],
        ),
    }

    if column_map["product_id"] is None:
        raise RuntimeError(
            "Cannot find product id column. Expected one of: "
            "product_id, asin, product_asin, id"
        )

    if column_map["product_text"] is None and column_map["title"] is None:
        raise RuntimeError(
            "Cannot build product text. Need product_text or product_title/title column."
        )

    return column_map


def load_products(products_path: Path, max_products: int) -> pd.DataFrame:
    if not products_path.exists():
        raise FileNotFoundError(f"products.parquet not found: {products_path}")

    safe_print(f"[Data] Reading products: {products_path}")
    df = pd.read_parquet(products_path)

    if len(df) == 0:
        raise RuntimeError("products.parquet is empty")

    safe_print(f"[Data] Total products in file: {len(df)}")

    df = df.head(max_products).copy()
    df = df.reset_index(drop=True)

    safe_print(f"[Data] Products selected for indexing: {len(df)}")

    return df


def create_or_check_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int,
    recreate: bool,
) -> None:
    existing = [c.name for c in client.get_collections().collections]

    safe_print(f"[Qdrant] Existing collections: {existing}")
    safe_print(f"[Qdrant] Target collection: {collection_name}")

    if collection_name in existing:
        info = client.get_collection(collection_name)
        points_count = info.points_count or 0

        if recreate:
            safe_print(f"[Qdrant] Recreate enabled. Deleting collection: {collection_name}")
            client.delete_collection(collection_name=collection_name)
        elif points_count > 0:
            raise RuntimeError(
                f"Target collection already exists and has {points_count} points: {collection_name}\n"
                f"To rebuild it, run with --recreate .\n"
                f"This protection is intentional to avoid accidental overwrite."
            )
        else:
            safe_print("[Qdrant] Target collection exists but is empty. Reusing it.")
            return

    safe_print(f"[Qdrant] Creating collection: {collection_name}")
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE,
        ),
    )


def get_embedding_provider():
    from tools.embedding_provider import get_embedding_provider as _get_embedding_provider

    provider = _get_embedding_provider()
    return provider


def embed_batch(provider: Any, texts: List[str]) -> List[List[float]]:
    """
    Prefer real batch method if provider supports it.
    Fall back to single embed_text calls if current provider only exposes embed_text.
    """

    if hasattr(provider, "embed_texts"):
        vectors = provider.embed_texts(texts)
    elif hasattr(provider, "embed_documents"):
        vectors = provider.embed_documents(texts)
    elif hasattr(provider, "encode"):
        vectors = provider.encode(texts)
    elif hasattr(provider, "embed_text"):
        vectors = [provider.embed_text(text) for text in texts]
    else:
        raise AttributeError(
            "Embedding provider has no supported method. "
            "Expected one of: embed_texts, embed_documents, encode, embed_text"
        )

    result: List[List[float]] = []
    for vector in vectors:
        if hasattr(vector, "tolist"):
            vector = vector.tolist()
        result.append([float(x) for x in vector])

    return result


def build_points(
    batch_df: pd.DataFrame,
    vectors: List[List[float]],
    column_map: Dict[str, Optional[str]],
    start_idx: int,
    expected_dim: int,
) -> List[PointStruct]:
    if len(batch_df) != len(vectors):
        raise RuntimeError(
            f"Batch size mismatch: rows={len(batch_df)}, vectors={len(vectors)}"
        )

    points: List[PointStruct] = []

    product_id_col = column_map["product_id"]
    assert product_id_col is not None

    for offset, (_, row) in enumerate(batch_df.iterrows()):
        vector = vectors[offset]

        if len(vector) != expected_dim:
            raise RuntimeError(
                f"Embedding dimension mismatch at row={start_idx + offset}: "
                f"expected={expected_dim}, actual={len(vector)}"
            )

        product_id = clean_value(row.get(product_id_col))
        title = clean_value(row.get(column_map.get("title"))) if column_map.get("title") else ""
        brand = clean_value(row.get(column_map.get("brand"))) if column_map.get("brand") else ""
        color = clean_value(row.get(column_map.get("color"))) if column_map.get("color") else ""
        bullet = clean_value(row.get(column_map.get("bullet"))) if column_map.get("bullet") else ""
        description = clean_value(row.get(column_map.get("description"))) if column_map.get("description") else ""

        payload = {
            "product_id": product_id,
            "product_title": title,
            "brand": brand,
            "color": color,
            "bullet": bullet,
            "description": description,
            "source": "amazon_esci_us_small",
            "embedding_provider": EXPECTED_PROVIDER,
            "embedding_model": EXPECTED_MODEL,
        }

        point = PointStruct(
            id=start_idx + offset,
            vector=vector,
            payload=payload,
        )
        points.append(point)

    return points


def write_report(report_dir: Path, report: Dict[str, Any]) -> Path:
    report_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    status = report.get("status", "unknown")
    collection = report.get("qdrant_collection", "unknown_collection")

    report_path = report_dir / f"{timestamp}_{collection}_{status}.json"

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--products-path",
        type=str,
        default=str(DEFAULT_PRODUCTS_PATH),
        help="Path to products.parquet",
    )

    parser.add_argument(
        "--max-products",
        type=int,
        default=DEFAULT_MAX_PRODUCTS,
        help="Max number of products to index",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Embedding/upsert batch size",
    )

    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate target DashScope collection if it already exists",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    start_time = time.time()
    start_time_str = now_str()

    report: Dict[str, Any] = {
        "status": "started",
        "stage": "dashscope_qdrant_index_build",
        "start_time": start_time_str,
        "products_path": str(Path(args.products_path).resolve()),
        "max_products": args.max_products,
        "batch_size": args.batch_size,
        "recreate": bool(args.recreate),
        "indexed_products": 0,
    }

    client: Optional[QdrantClient] = None

    try:
        safe_print("====== DashScope Qdrant Index Build ======")
        safe_print(f"[Start] {start_time_str}")

        if args.max_products <= 0:
            raise ValueError("--max-products must be positive")
        if args.batch_size <= 0:
            raise ValueError("--batch-size must be positive")

        load_env()
        env_info = validate_env()
        report.update(env_info)

        qdrant_path = env_info["qdrant_path"]
        collection_name = env_info["qdrant_collection"]
        expected_dim = int(env_info["embedding_dim"])

        safe_print("[Env] Validation passed")
        safe_print(f"[Env] EMBEDDING_PROVIDER={env_info['embedding_provider']}")
        safe_print(f"[Env] EMBEDDING_MODEL={env_info['embedding_model']}")
        safe_print(f"[Env] EMBEDDING_DIM={expected_dim}")
        safe_print(f"[Env] QDRANT_PATH={qdrant_path}")
        safe_print(f"[Env] QDRANT_COLLECTION={collection_name}")

        products_path = Path(args.products_path)
        if not products_path.is_absolute():
            products_path = PROJECT_ROOT / products_path

        df = load_products(products_path=products_path, max_products=args.max_products)

        column_map = detect_columns(df)
        report["column_map"] = column_map
        safe_print(f"[Data] Column map: {column_map}")

        safe_print("[Embedding] Loading provider")
        provider = get_embedding_provider()
        safe_print(f"[Embedding] Provider class: {provider.__class__.__name__}")

        safe_print("[Qdrant] Opening local client")
        client = QdrantClient(path=qdrant_path)

        create_or_check_collection(
            client=client,
            collection_name=collection_name,
            vector_size=expected_dim,
            recreate=args.recreate,
        )

        total = len(df)
        batch_size = args.batch_size

        safe_print("[Build] Start embedding and upserting")
        safe_print(f"[Build] total={total}, batch_size={batch_size}")

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch_df = df.iloc[start:end].copy()

            texts = [
                build_product_text(row=row, column_map=column_map)
                for _, row in batch_df.iterrows()
            ]

            batch_start_time = time.time()

            try:
                vectors = embed_batch(provider, texts)
                points = build_points(
                    batch_df=batch_df,
                    vectors=vectors,
                    column_map=column_map,
                    start_idx=start,
                    expected_dim=expected_dim,
                )

                client.upsert(
                    collection_name=collection_name,
                    points=points,
                )

            except Exception as batch_error:
                raise RuntimeError(
                    f"Failed at batch start={start}, end={end}. "
                    f"Error type={type(batch_error).__name__}, "
                    f"error={batch_error}"
                ) from batch_error

            elapsed_batch = time.time() - batch_start_time
            indexed = end
            report["indexed_products"] = indexed

            safe_print(
                f"[Progress] indexed={indexed}/{total}, "
                f"batch={start}-{end - 1}, "
                f"batch_time_sec={elapsed_batch:.2f}"
            )

        info = client.get_collection(collection_name)
        final_points_count = info.points_count or 0

        elapsed_total = time.time() - start_time
        end_time_str = now_str()

        report.update(
            {
                "status": "success",
                "end_time": end_time_str,
                "elapsed_sec": round(elapsed_total, 3),
                "indexed_products": total,
                "final_points_count": final_points_count,
                "vectors_config": str(info.config.params.vectors),
            }
        )

        report_path = write_report(DEFAULT_REPORT_DIR, report)

        safe_print("====== Build Finished ======")
        safe_print(f"[Result] status=success")
        safe_print(f"[Result] collection={collection_name}")
        safe_print(f"[Result] indexed_products={total}")
        safe_print(f"[Result] final_points_count={final_points_count}")
        safe_print(f"[Result] elapsed_sec={elapsed_total:.2f}")
        safe_print(f"[Result] report_path={report_path}")

        return 0

    except Exception as e:
        elapsed_total = time.time() - start_time
        end_time_str = now_str()

        report.update(
            {
                "status": "failed",
                "end_time": end_time_str,
                "elapsed_sec": round(elapsed_total, 3),
                "error_type": type(e).__name__,
                "error_message": str(e),
                "traceback": traceback.format_exc(),
            }
        )

        try:
            report_path = write_report(DEFAULT_REPORT_DIR, report)
        except Exception:
            report_path = None

        safe_print("====== Build Failed ======")
        safe_print(f"[Error] type={type(e).__name__}")
        safe_print(f"[Error] message={e}")
        if report_path:
            safe_print(f"[Error] report_path={report_path}")
        safe_print("[Error] traceback:")
        traceback.print_exc()

        return 1

    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    sys.exit(main())
