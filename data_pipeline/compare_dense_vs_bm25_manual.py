from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Set

from dotenv import load_dotenv

from tools.bm25_tool import BM25Tool
from tools.embedding_provider import get_embedding_provider
from tools.qdrant_tool import QdrantTool


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_BM25_INDEX_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bm25_index"
)

MANUAL_QUERIES: List[str] = [
    "waterproof bluetooth shower speaker",
    "lawn mower tire replacement",
    "running shoes women lightweight",
    "bluetooth adapter for pc",
    "iphone 12 phone case",
    "coffee grinder electric",
    "dog chew toys aggressive chewers",
    "wireless mouse laptop",
    "yoga mat non slip thick",
    "kids backpack school",
]


def clean_text(value: Any) -> str:
    if value is None:
        return ""

    text = str(value).strip()

    if text.lower() in {"nan", "none", "null"}:
        return ""

    return " ".join(text.split())


def shorten(text: str, max_len: int = 110) -> str:
    text = clean_text(text)

    if len(text) <= max_len:
        return text

    return text[: max_len - 3] + "..."


def get_payload_value(payload: Dict[str, Any], *keys: str) -> str:
    for key in keys:
        if key in payload:
            value = clean_text(payload.get(key))
            if value:
                return value
    return ""


def get_product_id(item: Dict[str, Any]) -> str:
    payload = item.get("payload") or {}
    return get_payload_value(payload, "product_id")


def get_query_embedding(provider: Any, query: str) -> List[float]:
    """
    兼容不同 EmbeddingProvider 的方法名。
    本脚本只做查询向量，不做索引构建。
    """
    if hasattr(provider, "embed_query"):
        vector = provider.embed_query(query)
    elif hasattr(provider, "embed_text"):
        vector = provider.embed_text(query)
    elif hasattr(provider, "embed_texts"):
        vectors = provider.embed_texts([query])
        vector = vectors[0]
    elif hasattr(provider, "embed_documents"):
        vectors = provider.embed_documents([query])
        vector = vectors[0]
    elif hasattr(provider, "encode"):
        vectors = provider.encode([query])
        vector = vectors[0]
    else:
        raise AttributeError(
            "Embedding provider has no supported query embedding method. "
            "Expected one of: embed_query, embed_text, embed_texts, embed_documents, encode"
        )

    if hasattr(vector, "tolist"):
        vector = vector.tolist()

    return [float(x) for x in vector]


def format_one_line(item: Dict[str, Any]) -> str:
    payload = item.get("payload") or {}

    product_id = get_payload_value(payload, "product_id")
    title = get_payload_value(payload, "product_title", "title")
    brand = get_payload_value(payload, "product_brand", "brand")
    color = get_payload_value(payload, "product_color", "color")

    score = item.get("score")
    item_id = item.get("id")

    return (
        f"id={item_id} | "
        f"score={score} | "
        f"product_id={product_id} | "
        f"title={shorten(title)} | "
        f"brand={brand} | "
        f"color={color}"
    )


def print_ranked_list(name: str, results: List[Dict[str, Any]]) -> None:
    print(f"[{name} Top5]")

    if not results:
        print("  [No results]")
        return

    for rank, item in enumerate(results, start=1):
        print(f"  {rank}. {format_one_line(item)}")


def product_id_set(results: List[Dict[str, Any]]) -> Set[str]:
    ids: Set[str] = set()

    for item in results:
        product_id = get_product_id(item)
        if product_id:
            ids.add(product_id)

    return ids


def print_comparison(
    query: str,
    dense_results: List[Dict[str, Any]],
    bm25_results: List[Dict[str, Any]],
) -> None:
    dense_ids = product_id_set(dense_results)
    bm25_ids = product_id_set(bm25_results)
    overlap_ids = sorted(dense_ids & bm25_ids)

    print("=" * 120)
    print(f"QUERY: {query}")
    print("=" * 120)

    print_ranked_list("DashScope Dense", dense_results)
    print()
    print_ranked_list("BM25", bm25_results)
    print()

    if overlap_ids:
        print(f"[Overlap] has_overlap=True, product_ids={overlap_ids}")
    else:
        print("[Overlap] has_overlap=False, product_ids=[]")

    print()


def main() -> int:
    dense_tool = None

    try:
        print("====== Dense vs BM25 Manual Compare ======")

        env_path = PROJECT_ROOT / ".env"
        load_dotenv(dotenv_path=env_path, override=True)

        print("[Dense] Loading embedding provider")
        provider = get_embedding_provider()
        print(f"[Dense] Provider class: {provider.__class__.__name__}")

        print("[Dense] Opening QdrantTool")
        dense_tool = QdrantTool()
        dense_info = dense_tool.get_collection_info()
        print(f"[Dense] Collection info: {dense_info}")

        print("[BM25] Loading BM25 index")
        bm25_tool = BM25Tool.load(DEFAULT_BM25_INDEX_DIR)
        print(f"[BM25] Loaded products: {bm25_tool.count()}")
        print(f"[BM25] Metadata: {bm25_tool.metadata}")
        print()

        for query in MANUAL_QUERIES:
            query_vector = get_query_embedding(provider, query)

            dense_results = dense_tool.search(
                query_vector=query_vector,
                top_k=5,
            )

            bm25_results = bm25_tool.search(
                query=query,
                top_k=5,
            )

            print_comparison(
                query=query,
                dense_results=dense_results,
                bm25_results=bm25_results,
            )

        print("====== Dense vs BM25 Manual Compare Finished ======")
        return 0

    except Exception as e:
        print("====== Dense vs BM25 Manual Compare Failed ======")
        print(f"[Error] type={type(e).__name__}")
        print(f"[Error] message={e}")
        return 1

    finally:
        if dense_tool is not None:
            dense_tool.close()


if __name__ == "__main__":
    sys.exit(main())
