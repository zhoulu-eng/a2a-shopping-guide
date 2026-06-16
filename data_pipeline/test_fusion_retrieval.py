from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv

from tools.bm25_tool import BM25Tool
from tools.embedding_provider import get_embedding_provider
from tools.fusion_tool import fuse_by_rrf, fuse_by_weighted_score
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

# 融合时内部多取一些候选，避免只在 Dense Top5 + BM25 Top5 这 10 个候选里做融合。
# 注意：这里只影响独立实验脚本，不影响主链路。
FUSION_CANDIDATE_TOP_K = 20


def clean_text(value: Any) -> str:
    if value is None:
        return ""

    text = str(value).strip()

    if text.lower() in {"nan", "none", "null"}:
        return ""

    return " ".join(text.split())


def shorten(text: Any, max_len: int = 100) -> str:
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


def get_query_embedding(provider: Any, query: str) -> List[float]:
    """
    兼容不同 EmbeddingProvider 的查询向量方法。
    本脚本只做独立实验，不构建索引。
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


def format_fusion_debug(item: Dict[str, Any]) -> str:
    debug = item.get("fusion_debug")

    if not debug:
        return "{}"

    return json.dumps(
        debug,
        ensure_ascii=False,
        sort_keys=True,
    )


def print_ranked_list(
    title: str,
    results: List[Dict[str, Any]],
    top_k: int = DISPLAY_TOP_K,
) -> None:
    print(f"[{title}]")

    if not results:
        print("  [No results]")
        return

    for rank, item in enumerate(results[:top_k], start=1):
        payload = item.get("payload") or {}

        product_id = get_payload_value(payload, "product_id")
        product_title = get_payload_value(payload, "product_title", "title")
        score = item.get("score")

        print(f"  rank={rank}")
        print(f"    score={score}")
        print(f"    product_id={product_id}")
        print(f"    product_title={shorten(product_title)}")
        print(f"    fusion_debug={format_fusion_debug(item)}")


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

    try:
        print("====== Fusion Retrieval Test ======")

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

        print(f"[Config] DISPLAY_TOP_K={DISPLAY_TOP_K}")
        print(f"[Config] FUSION_CANDIDATE_TOP_K={FUSION_CANDIDATE_TOP_K}")
        print()

        for query in MANUAL_QUERIES:
            print("=" * 120)
            print(f"QUERY: {query}")
            print("=" * 120)

            try:
                query_vector = get_query_embedding(provider, query)
            except Exception as e:
                print("[Dense] Query embedding failed")
                print(f"[Error] type={type(e).__name__}")
                print(f"[Error] message={e}")
                maybe_print_ssl_advice(e)
                print()
                continue

            try:
                dense_results = dense_tool.search(
                    query_vector=query_vector,
                    top_k=FUSION_CANDIDATE_TOP_K,
                )
            except Exception as e:
                print("[Dense] Qdrant search failed")
                print(f"[Error] type={type(e).__name__}")
                print(f"[Error] message={e}")
                maybe_print_ssl_advice(e)
                print()
                continue

            try:
                bm25_results = bm25_tool.search(
                    query=query,
                    top_k=FUSION_CANDIDATE_TOP_K,
                )
            except Exception as e:
                print("[BM25] Search failed")
                print(f"[Error] type={type(e).__name__}")
                print(f"[Error] message={e}")
                print()
                continue

            try:
                rrf_results = fuse_by_rrf(
                    dense_results=dense_results,
                    bm25_results=bm25_results,
                    top_k=DISPLAY_TOP_K,
                    k=60,
                    dense_weight=1.0,
                    bm25_weight=1.0,
                )
            except Exception as e:
                print("[Fusion] RRF fusion failed")
                print(f"[Error] type={type(e).__name__}")
                print(f"[Error] message={e}")
                print()
                continue

            try:
                weighted_results = fuse_by_weighted_score(
                    dense_results=dense_results,
                    bm25_results=bm25_results,
                    top_k=DISPLAY_TOP_K,
                    dense_weight=0.6,
                    bm25_weight=0.4,
                )
            except Exception as e:
                print("[Fusion] Weighted score fusion failed")
                print(f"[Error] type={type(e).__name__}")
                print(f"[Error] message={e}")
                print()
                continue

            print_ranked_list("Dense Top5", dense_results)
            print()
            print_ranked_list("BM25 Top5", bm25_results)
            print()
            print_ranked_list("RRF Fusion Top5", rrf_results)
            print()
            print_ranked_list("Weighted Fusion Top5", weighted_results)
            print()

        print("====== Fusion Retrieval Test Finished ======")
        return 0

    except Exception as e:
        print("====== Fusion Retrieval Test Failed ======")
        print(f"[Error] type={type(e).__name__}")
        print(f"[Error] message={e}")
        maybe_print_ssl_advice(e)
        return 1

    finally:
        if dense_tool is not None:
            dense_tool.close()


if __name__ == "__main__":
    sys.exit(main())
