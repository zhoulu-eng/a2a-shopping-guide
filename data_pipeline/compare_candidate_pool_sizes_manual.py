from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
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

REPORT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "candidate_pool_reports"
)

REPORT_PATH = (
    REPORT_DIR
    / "candidate_pool_compare.json"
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
POOL_SIZES = [20, 50, 100]
MAX_POOL_SIZE = max(POOL_SIZES)


def clean_text(value: Any) -> str:
    if value is None:
        return ""

    text = str(value).strip()

    if text.lower() in {"nan", "none", "null"}:
        return ""

    return " ".join(text.split())


def shorten(value: Any, max_len: int = 140) -> str:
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


def extract_filter_reasons(item: Dict[str, Any]) -> List[str]:
    """
    兼容两种结构：

    1. filter_candidates 返回的 filtered item：
       {
         "product_id": "...",
         "product_title": "...",
         "filter_reasons": [...]
       }

    2. add_filter_debug 后的原始候选：
       {
         "payload": {...},
         "filter_debug": {
           "filter_reasons": [...]
         }
       }
    """
    top_level_value = item.get("filter_reasons")

    if isinstance(top_level_value, list):
        return [
            clean_text(x)
            for x in top_level_value
            if clean_text(x)
        ]

    if isinstance(top_level_value, str) and clean_text(top_level_value):
        return [clean_text(top_level_value)]

    filter_debug = item.get("filter_debug") or {}

    for key in ["filter_reasons", "reasons", "reason"]:
        value = filter_debug.get(key)

        if isinstance(value, list):
            return [
                clean_text(x)
                for x in value
                if clean_text(x)
            ]

        if isinstance(value, str) and clean_text(value):
            return [clean_text(value)]

    return []


def compact_result_item(item: Dict[str, Any]) -> Dict[str, Any]:
    payload = get_payload(item)
    fusion_debug = item.get("fusion_debug") or {}
    filter_debug = item.get("filter_debug") or {}

    product_id = (
        get_payload_value(payload, "product_id")
        or clean_text(item.get("product_id"))
    )

    product_title = (
        get_payload_value(payload, "product_title", "title")
        or clean_text(item.get("product_title"))
        or clean_text(item.get("title"))
    )

    product_brand = (
        get_payload_value(payload, "product_brand", "brand")
        or clean_text(item.get("product_brand"))
        or clean_text(item.get("brand"))
    )

    return {
        "id": item.get("id"),
        "score": item.get("score"),
        "product_id": product_id,
        "product_title": product_title,
        "product_brand": product_brand,
        "dense_rank": fusion_debug.get("dense_rank"),
        "bm25_rank": fusion_debug.get("bm25_rank"),
        "source": fusion_debug.get("source"),
        "keep": filter_debug.get("keep"),
        "filter_reasons": extract_filter_reasons(item),
    }


def reason_counter_from_filtered_items(
    filtered_items: List[Dict[str, Any]],
) -> Dict[str, int]:
    counter: Counter[str] = Counter()

    for item in filtered_items:
        reasons = extract_filter_reasons(item)

        if not reasons:
            counter["unknown_reason"] += 1
            continue

        for reason in reasons:
            counter[reason] += 1

    return dict(counter.most_common())


def get_query_embedding(provider: Any, query: str) -> List[float]:
    """
    兼容不同 EmbeddingProvider 的查询向量方法。
    当前主链路应该走 DashScopeEmbeddingProvider。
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

    return list(vector)


def run_one_pool_size(
    query: str,
    pool_size: int,
    dense_results_max: List[Dict[str, Any]],
    bm25_results_max: List[Dict[str, Any]],
) -> Dict[str, Any]:
    dense_results = dense_results_max[:pool_size]
    bm25_results = bm25_results_max[:pool_size]

    rrf_results = fuse_by_rrf(
        dense_results=dense_results,
        bm25_results=bm25_results,
        top_k=pool_size,
        k=60,
        dense_weight=1.0,
        bm25_weight=1.0,
    )

    filter_result = filter_candidates(
        query=query,
        candidates=rrf_results,
        top_k=pool_size,
        mode="hard",
    )

    kept_items = filter_result.get("kept") or []
    filtered_items = filter_result.get("filtered") or []
    summary = filter_result.get("summary") or {}

    before_top5 = [
        compact_result_item(item)
        for item in rrf_results[:DISPLAY_TOP_K]
    ]

    after_top5 = [
        compact_result_item(item)
        for item in kept_items[:DISPLAY_TOP_K]
    ]

    reason_counts = reason_counter_from_filtered_items(filtered_items)

    return {
        "query": query,
        "pool_size": pool_size,
        "dense_candidate_count": len(dense_results),
        "bm25_candidate_count": len(bm25_results),
        "rrf_candidate_count": len(rrf_results),
        "before_filter_top5": before_top5,
        "after_filter_top5": after_top5,
        "kept_count_after_filter": len(kept_items),
        "filtered_count": len(filtered_items),
        "filter_reason_counts": reason_counts,
        "filter_summary": summary,
        "constraints": filter_result.get("constraints") or {},
    }


def print_compact_titles(title: str, items: List[Dict[str, Any]]) -> None:
    print(f"[{title}]")

    if not items:
        print("  [No results]")
        return

    for rank, item in enumerate(items[:DISPLAY_TOP_K], start=1):
        print(
            f"  {rank}. "
            f"product_id={item.get('product_id')} | "
            f"title={shorten(item.get('product_title'))}"
        )


def main() -> int:
    dense_tool = None

    try:
        print("====== Candidate Pool Size Compare Manual ======")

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

        REPORT_DIR.mkdir(parents=True, exist_ok=True)

        query_reports: List[Dict[str, Any]] = []

        for query in MANUAL_QUERIES:
            print("=" * 120)
            print(f"QUERY: {query}")

            print("[Dense] Embedding query once")
            query_vector = get_query_embedding(provider, query)

            dense_results_max = dense_tool.search(
                query_vector=query_vector,
                top_k=MAX_POOL_SIZE,
            )

            bm25_results_max = bm25_tool.search(
                query=query,
                top_k=MAX_POOL_SIZE,
            )

            pool_reports: List[Dict[str, Any]] = []

            for pool_size in POOL_SIZES:
                pool_report = run_one_pool_size(
                    query=query,
                    pool_size=pool_size,
                    dense_results_max=dense_results_max,
                    bm25_results_max=bm25_results_max,
                )
                pool_reports.append(pool_report)

                print("-" * 80)
                print(f"[Pool Size] {pool_size}")
                print(
                    "[Counts] "
                    f"dense={pool_report['dense_candidate_count']} | "
                    f"bm25={pool_report['bm25_candidate_count']} | "
                    f"rrf={pool_report['rrf_candidate_count']} | "
                    f"kept_after_filter={pool_report['kept_count_after_filter']} | "
                    f"filtered={pool_report['filtered_count']}"
                )
                print(f"[Filter Reasons] {pool_report['filter_reason_counts']}")
                print_compact_titles(
                    "Before Filter Top5",
                    pool_report["before_filter_top5"],
                )
                print_compact_titles(
                    "After Filter Top5",
                    pool_report["after_filter_top5"],
                )

            query_reports.append(
                {
                    "query": query,
                    "max_pool_size": MAX_POOL_SIZE,
                    "dense_max_candidate_count": len(dense_results_max),
                    "bm25_max_candidate_count": len(bm25_results_max),
                    "pool_reports": pool_reports,
                }
            )

            print()

        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "project_root": str(PROJECT_ROOT),
            "config": {
                "display_top_k": DISPLAY_TOP_K,
                "pool_sizes": POOL_SIZES,
                "max_pool_size": MAX_POOL_SIZE,
                "bm25_index_dir": str(DEFAULT_BM25_INDEX_DIR),
                "report_path": str(REPORT_PATH),
            },
            "dense_collection_info": dense_info,
            "bm25_metadata": bm25_tool.metadata,
            "query_reports": query_reports,
            "overall_summary": {
                "query_count": len(query_reports),
                "pool_sizes": POOL_SIZES,
                "report_path": str(REPORT_PATH),
            },
        }

        REPORT_PATH.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print("=" * 120)
        print("[Result] status=success")
        print(f"[Result] report_path={REPORT_PATH}")
        print("[Result] overall_summary:")
        print(json.dumps(report["overall_summary"], ensure_ascii=False, indent=2))

        return 0

    except Exception as exc:
        print("=" * 120)
        print("[Result] status=failed")
        print(f"[Error] {type(exc).__name__}: {exc}")
        return 1

    finally:
        if dense_tool is not None:
            dense_tool.close()


if __name__ == "__main__":
    raise SystemExit(main())
