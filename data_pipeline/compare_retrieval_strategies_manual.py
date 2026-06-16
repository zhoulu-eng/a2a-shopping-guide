from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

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

REPORT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "retrieval_compare_reports"
)

REPORT_PATH = REPORT_DIR / "compare_retrieval_strategies_manual.json"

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

# 融合候选多取一些，只影响本实验脚本，不影响主链路。
FUSION_CANDIDATE_TOP_K = 20


def clean_text(value: Any) -> str:
    if value is None:
        return ""

    text = str(value).strip()

    if text.lower() in {"nan", "none", "null"}:
        return ""

    return " ".join(text.split())


def shorten(value: Any, max_len: int = 90) -> str:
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


def get_product_key(item: Dict[str, Any]) -> str:
    """
    用于重叠统计的 key：

    1. 优先 product_id
    2. 没有 product_id 时 fallback 到 id
    """
    payload = get_payload(item)

    product_id = get_payload_value(payload, "product_id")
    if product_id:
        return f"product_id:{product_id}"

    item_id = clean_text(item.get("id"))
    if item_id:
        return f"id:{item_id}"

    return ""


def product_key_set(results: List[Dict[str, Any]]) -> Set[str]:
    keys: Set[str] = set()

    for item in results:
        key = get_product_key(item)
        if key:
            keys.add(key)

    return keys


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


def to_display_item(item: Dict[str, Any]) -> Dict[str, Any]:
    payload = get_payload(item)

    return {
        "id": clean_text(item.get("id")),
        "score": item.get("score"),
        "product_id": get_payload_value(payload, "product_id"),
        "product_title": get_payload_value(payload, "product_title", "title"),
        "fusion_debug": item.get("fusion_debug") or {},
    }


def print_compact_list(
    title: str,
    results: List[Dict[str, Any]],
    top_k: int = DISPLAY_TOP_K,
) -> None:
    print(f"[{title}]")

    if not results:
        print("  [No results]")
        return

    for rank, item in enumerate(results[:top_k], start=1):
        display_item = to_display_item(item)

        score = display_item["score"]
        product_id = display_item["product_id"]
        product_title = display_item["product_title"]

        print(
            f"  {rank}. "
            f"score={score} | "
            f"product_id={product_id} | "
            f"title={shorten(product_title)}"
        )


def compact_for_report(
    results: List[Dict[str, Any]],
    top_k: int = DISPLAY_TOP_K,
) -> List[Dict[str, Any]]:
    compact_items: List[Dict[str, Any]] = []

    for rank, item in enumerate(results[:top_k], start=1):
        display_item = to_display_item(item)

        compact_items.append(
            {
                "rank": rank,
                "id": display_item["id"],
                "score": display_item["score"],
                "product_id": display_item["product_id"],
                "product_title": display_item["product_title"],
                "fusion_debug": display_item["fusion_debug"],
            }
        )

    return compact_items


def overlap_count(
    left_results: List[Dict[str, Any]],
    right_results: List[Dict[str, Any]],
) -> int:
    left_keys = product_key_set(left_results[:DISPLAY_TOP_K])
    right_keys = product_key_set(right_results[:DISPLAY_TOP_K])

    return len(left_keys & right_keys)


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
    report: Dict[str, Any] = {
        "experiment": "BM25 + DashScope dense fusion manual compare",
        "display_top_k": DISPLAY_TOP_K,
        "fusion_candidate_top_k": FUSION_CANDIDATE_TOP_K,
        "queries": [],
    }

    failed_count = 0

    try:
        print("====== Retrieval Strategies Manual Compare ======")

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
        print(f"[Config] FUSION_CANDIDATE_TOP_K={FUSION_CANDIDATE_TOP_K}")
        print()

        for query in MANUAL_QUERIES:
            print("=" * 120)
            print(f"QUERY: {query}")
            print("=" * 120)

            query_report: Dict[str, Any] = {
                "query": query,
                "status": "success",
            }

            try:
                query_vector = get_query_embedding(provider, query)

                dense_results = dense_tool.search(
                    query_vector=query_vector,
                    top_k=FUSION_CANDIDATE_TOP_K,
                )

                bm25_results = bm25_tool.search(
                    query=query,
                    top_k=FUSION_CANDIDATE_TOP_K,
                )

                rrf_results = fuse_by_rrf(
                    dense_results=dense_results,
                    bm25_results=bm25_results,
                    top_k=DISPLAY_TOP_K,
                    k=60,
                    dense_weight=1.0,
                    bm25_weight=1.0,
                )

                weighted_results = fuse_by_weighted_score(
                    dense_results=dense_results,
                    bm25_results=bm25_results,
                    top_k=DISPLAY_TOP_K,
                    dense_weight=0.6,
                    bm25_weight=0.4,
                )

                print_compact_list("Dense Top5", dense_results)
                print()
                print_compact_list("BM25 Top5", bm25_results)
                print()
                print_compact_list("RRF Top5", rrf_results)
                print()
                print_compact_list("Weighted Top5", weighted_results)
                print()

                dense_bm25_overlap = overlap_count(dense_results, bm25_results)
                rrf_dense_overlap = overlap_count(rrf_results, dense_results)
                rrf_bm25_overlap = overlap_count(rrf_results, bm25_results)

                print("[Overlap Count]")
                print(f"  Dense ∩ BM25 Top5 = {dense_bm25_overlap}")
                print(f"  RRF ∩ Dense Top5  = {rrf_dense_overlap}")
                print(f"  RRF ∩ BM25 Top5   = {rrf_bm25_overlap}")
                print()

                query_report.update(
                    {
                        "dense_top5": compact_for_report(dense_results),
                        "bm25_top5": compact_for_report(bm25_results),
                        "rrf_top5": compact_for_report(rrf_results),
                        "weighted_top5": compact_for_report(weighted_results),
                        "overlap_count": {
                            "dense_bm25_top5": dense_bm25_overlap,
                            "rrf_dense_top5": rrf_dense_overlap,
                            "rrf_bm25_top5": rrf_bm25_overlap,
                        },
                    }
                )

            except Exception as e:
                failed_count += 1

                print("[Query Failed]")
                print(f"[Error] query={query}")
                print(f"[Error] type={type(e).__name__}")
                print(f"[Error] message={e}")
                maybe_print_ssl_advice(e)
                print()

                query_report.update(
                    {
                        "status": "failed",
                        "error_type": type(e).__name__,
                        "error_message": str(e),
                    }
                )

            report["queries"].append(query_report)

        REPORT_DIR.mkdir(parents=True, exist_ok=True)

        with REPORT_PATH.open("w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        print("====== Retrieval Strategies Manual Compare Finished ======")
        print(f"[Report] saved_to={REPORT_PATH}")

        if failed_count > 0:
            print(f"[Result] finished_with_failed_queries={failed_count}")
            return 1

        print("[Result] status=success")
        return 0

    except Exception as e:
        print("====== Retrieval Strategies Manual Compare Failed ======")
        print(f"[Error] type={type(e).__name__}")
        print(f"[Error] message={e}")
        maybe_print_ssl_advice(e)
        return 1

    finally:
        if dense_tool is not None:
            dense_tool.close()


if __name__ == "__main__":
    sys.exit(main())
