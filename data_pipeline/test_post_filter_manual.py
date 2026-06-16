from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv

from tools.bm25_tool import BM25Tool
from tools.embedding_provider import get_embedding_provider
from tools.fusion_tool import fuse_by_rrf
from tools.post_filter_tool import filter_candidates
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

DISPLAY_TOP_K = 5

# 过滤需要比 Top5 多看一些候选。
# 否则如果原始 RRF Top5 里有 3 个被过滤，过滤后就很难补到 5 个。
RETRIEVAL_TOP_K = 20
RRF_INPUT_TOP_K = 20


def clean_text(value: Any) -> str:
    if value is None:
        return ""

    text = str(value).strip()

    if text.lower() in {"nan", "none", "null"}:
        return ""

    return " ".join(text.split())


def shorten(value: Any, max_len: int = 100) -> str:
    text = clean_text(value)

    if len(text) <= max_len:
        return text

    return text[: max_len - 3] + "..."


def get_payload(item: Dict[str, Any]) -> Dict[str, Any]:
    payload = item.get("payload") or {}
    if isinstance(payload, dict):
        return payload
    return {}


def get_payload_value(payload: Dict[str, Any], *keys: str) -> str:
    for key in keys:
        if key in payload:
            value = clean_text(payload.get(key))
            if value:
                return value
    return ""


def get_query_embedding(provider: Any, query: str) -> List[float]:
    """
    兼容不同 EmbeddingProvider 的查询向量方法。
    本脚本只做查询向量，不构建索引。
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


def print_result_list(
    title: str,
    results: List[Dict[str, Any]],
    top_k: int = DISPLAY_TOP_K,
) -> None:
    print(f"[{title}]")

    if not results:
        print("  [No results]")
        return

    for rank, item in enumerate(results[:top_k], start=1):
        payload = get_payload(item)

        score = item.get("score")
        product_id = get_payload_value(payload, "product_id")
        product_title = get_payload_value(payload, "product_title", "title")
        filter_debug = item.get("filter_debug") or {}
        fusion_debug = item.get("fusion_debug") or {}

        dense_rank = fusion_debug.get("dense_rank")
        bm25_rank = fusion_debug.get("bm25_rank")

        debug_parts = []
        if dense_rank is not None:
            debug_parts.append(f"dense_rank={dense_rank}")
        if bm25_rank is not None:
            debug_parts.append(f"bm25_rank={bm25_rank}")
        if filter_debug:
            debug_parts.append(f"filter_keep={filter_debug.get('keep')}")

        debug_text = " | ".join(debug_parts)

        if debug_text:
            debug_text = " | " + debug_text

        print(
            f"  {rank}. "
            f"score={score} | "
            f"product_id={product_id} | "
            f"title={shorten(product_title)}"
            f"{debug_text}"
        )


def print_filtered_items(filtered: List[Dict[str, Any]]) -> None:
    print("[Filtered Items]")

    if not filtered:
        print("  [No filtered items]")
        return

    for idx, item in enumerate(filtered, start=1):
        product_id = clean_text(item.get("product_id"))
        product_title = clean_text(item.get("product_title"))
        reasons = item.get("filter_reasons") or []

        print(
            f"  {idx}. "
            f"product_id={product_id} | "
            f"title={shorten(product_title)}"
        )

        for reason in reasons:
            print(f"     - {reason}")


def maybe_print_ssl_advice(error: Exception) -> None:
    message = str(error).lower()

    ssl_keywords = [
        "ssl",
        "eof",
        "connection reset",
        "connection aborted",
        "proxy",
        "tls",
    ]

    if any(keyword in message for keyword in ssl_keywords):
        print(
            "[Advice] 如果这是 DashScope 请求阶段报错，优先检查："
            "代理、VPN、TUN 模式、公司网络证书、网络拦截。"
        )


def main() -> int:
    dense_tool = None
    failed_count = 0

    try:
        print("====== Post Filter Manual Test ======")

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

        print(f"[Config] DISPLAY_TOP_K={DISPLAY_TOP_K}")
        print(f"[Config] RETRIEVAL_TOP_K={RETRIEVAL_TOP_K}")
        print(f"[Config] RRF_INPUT_TOP_K={RRF_INPUT_TOP_K}")
        print()

        for query in MANUAL_QUERIES:
            print("=" * 120)
            print(f"QUERY: {query}")
            print("=" * 120)

            try:
                query_vector = get_query_embedding(provider, query)

                dense_results = dense_tool.search(
                    query_vector=query_vector,
                    top_k=RETRIEVAL_TOP_K,
                )

                bm25_results = bm25_tool.search(
                    query=query,
                    top_k=RETRIEVAL_TOP_K,
                )

                rrf_results = fuse_by_rrf(
                    dense_results=dense_results,
                    bm25_results=bm25_results,
                    top_k=RRF_INPUT_TOP_K,
                    k=60,
                    dense_weight=1.0,
                    bm25_weight=1.0,
                )

                filter_result = filter_candidates(
                    query=query,
                    candidates=rrf_results,
                    top_k=DISPLAY_TOP_K,
                    mode="hard",
                )

                print_result_list("Original RRF Top5", rrf_results, top_k=DISPLAY_TOP_K)
                print()

                print_result_list(
                    "Filtered RRF Top5",
                    filter_result.get("kept") or [],
                    top_k=DISPLAY_TOP_K,
                )
                print()

                print_filtered_items(filter_result.get("filtered") or [])
                print()

                summary = filter_result.get("summary") or {}
                print("[Filter Summary]")
                print(f"  input_count={summary.get('input_count')}")
                print(f"  kept_count={summary.get('kept_count')}")
                print(f"  filtered_count={summary.get('filtered_count')}")
                print()

            except Exception as query_error:
                failed_count += 1
                print(f"[Query Error] query={query}")
                print(f"[Error Type] {query_error.__class__.__name__}")
                print(f"[Error Message] {query_error}")
                maybe_print_ssl_advice(query_error)
                print()

        if failed_count > 0:
            print("====== Post Filter Manual Test Finished With Errors ======")
            print(f"[Result] status=partial_success, failed_count={failed_count}")
            return 1

        print("====== Post Filter Manual Test Finished ======")
        print("[Result] status=success")
        return 0

    except Exception as error:
        print("====== Post Filter Manual Test Failed ======")
        print(f"[Error Type] {error.__class__.__name__}")
        print(f"[Error Message] {error}")
        maybe_print_ssl_advice(error)
        return 1

    finally:
        if dense_tool is not None and hasattr(dense_tool, "close"):
            dense_tool.close()


if __name__ == "__main__":
    raise SystemExit(main())
