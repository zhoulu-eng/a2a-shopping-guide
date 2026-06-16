from __future__ import annotations

import json
import re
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
    / "filter_compare_reports"
)

REPORT_PATH = (
    REPORT_DIR
    / "compare_before_after_filter_manual.json"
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
RETRIEVAL_TOP_K = 20
RRF_INPUT_TOP_K = 20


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


def normalize_text(value: Any) -> str:
    text = clean_text(value).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def has_word(text: str, word: str) -> bool:
    normalized_text = normalize_text(text)
    normalized_word = normalize_text(word)

    if not normalized_word:
        return False

    return re.search(
        rf"\b{re.escape(normalized_word)}\b",
        normalized_text,
    ) is not None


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


def compact_result_item(item: Dict[str, Any]) -> Dict[str, Any]:
    payload = get_payload(item)
    fusion_debug = item.get("fusion_debug") or {}
    filter_debug = item.get("filter_debug") or {}

    return {
        "id": item.get("id"),
        "score": item.get("score"),
        "product_id": get_payload_value(payload, "product_id"),
        "product_title": get_payload_value(payload, "product_title", "title"),
        "dense_rank": fusion_debug.get("dense_rank"),
        "bm25_rank": fusion_debug.get("bm25_rank"),
        "filter_keep": filter_debug.get("keep"),
    }


def compact_filtered_item(item: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": item.get("id"),
        "score": item.get("score"),
        "product_id": clean_text(item.get("product_id")),
        "product_title": clean_text(item.get("product_title")),
        "filter_reasons": item.get("filter_reasons") or [],
    }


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


def title_coverage_count(query: str, payloads: List[Dict[str, Any]]) -> int:
    """
    粗略统计 10k 商品标题中是否存在目标商品。

    这个统计不是评测指标，只用于解释过滤后候选不足是否来自商品库覆盖不足。
    """
    def title(payload: Dict[str, Any]) -> str:
        return clean_text(payload.get("product_title"))

    if query == "iphone 12 phone case":
        return sum(
            1
            for payload in payloads
            if has_word(title(payload), "iphone")
            and has_word(title(payload), "12")
            and has_word(title(payload), "case")
        )

    if query == "wireless mouse laptop":
        return sum(
            1
            for payload in payloads
            if has_word(title(payload), "wireless")
            and has_word(title(payload), "mouse")
            and not has_word(title(payload), "wired")
            and not has_word(title(payload), "corded")
        )

    if query == "coffee grinder electric":
        return sum(
            1
            for payload in payloads
            if has_word(title(payload), "coffee")
            and has_word(title(payload), "grinder")
        )

    if query == "dog chew toys aggressive chewers":
        return sum(
            1
            for payload in payloads
            if has_word(title(payload), "dog")
            and (
                has_word(title(payload), "chew")
                or has_word(title(payload), "chews")
                or has_word(title(payload), "toy")
                or has_word(title(payload), "toys")
            )
        )

    if query == "yoga mat non slip thick":
        return sum(
            1
            for payload in payloads
            if has_word(title(payload), "yoga")
            and has_word(title(payload), "mat")
        )

    if query == "kids backpack school":
        return sum(
            1
            for payload in payloads
            if has_word(title(payload), "backpack")
            or has_word(title(payload), "bookbag")
            or has_word(title(payload), "schoolbag")
        )

    return -1


def classify_query_status(
    query: str,
    before_top5: List[Dict[str, Any]],
    after_top5: List[Dict[str, Any]],
    filtered_count: int,
    title_coverage: int,
) -> str:
    """
    人工诊断用粗分类，不作为自动评测指标。
    """
    after_count = len(after_top5)

    if after_count == 0:
        if title_coverage == 0:
            return "reasonable_empty_due_to_library_coverage"
        return "empty_after_filter_need_manual_check"

    if filtered_count == 0:
        return "unchanged_or_already_good"

    if after_count < DISPLAY_TOP_K:
        return "improved_but_candidate_shortage"

    return "improved_or_cleaned"


def print_compact_list(title: str, items: List[Dict[str, Any]]) -> None:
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
        print("====== Compare Before After Filter Manual ======")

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

            before_top5 = [
                compact_result_item(item)
                for item in rrf_results[:DISPLAY_TOP_K]
            ]

            after_top5 = [
                compact_result_item(item)
                for item in (filter_result.get("kept") or [])[:DISPLAY_TOP_K]
            ]

            filtered_items = [
                compact_filtered_item(item)
                for item in (filter_result.get("filtered") or [])
            ]

            summary = filter_result.get("summary") or {}
            title_coverage = title_coverage_count(
                query=query,
                payloads=bm25_tool.payloads,
            )

            query_status = classify_query_status(
                query=query,
                before_top5=before_top5,
                after_top5=after_top5,
                filtered_count=int(summary.get("filtered_count") or 0),
                title_coverage=title_coverage,
            )

            query_report = {
                "query": query,
                "query_status": query_status,
                "title_coverage_count_in_10k": title_coverage,
                "constraints": filter_result.get("constraints") or {},
                "summary": summary,
                "before_rrf_top5": before_top5,
                "after_filter_top5": after_top5,
                "filtered_items": filtered_items,
            }

            query_reports.append(query_report)

            print(f"[Status] {query_status}")
            print(f"[Title Coverage Count In 10k] {title_coverage}")
            print(f"[Filter Summary] {summary}")

            print_compact_list("Before RRF Top5", before_top5)
            print_compact_list("After Filter Top5", after_top5)
            print()

        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "project_root": str(PROJECT_ROOT),
            "config": {
                "display_top_k": DISPLAY_TOP_K,
                "retrieval_top_k": RETRIEVAL_TOP_K,
                "rrf_input_top_k": RRF_INPUT_TOP_K,
                "bm25_index_dir": str(DEFAULT_BM25_INDEX_DIR),
                "report_path": str(REPORT_PATH),
            },
            "dense_collection_info": dense_info,
            "bm25_metadata": bm25_tool.metadata,
            "query_reports": query_reports,
            "overall_summary": {
                "total_queries": len(query_reports),
                "status_counts": {
                    status: sum(
                        1
                        for item in query_reports
                        if item.get("query_status") == status
                    )
                    for status in sorted(
                        set(
                            item.get("query_status")
                            for item in query_reports
                        )
                    )
                },
            },
        }

        REPORT_PATH.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print("=" * 120)
        print("[Report] saved_to=" + str(REPORT_PATH))
        print("[Overall Summary]")
        print(json.dumps(report["overall_summary"], ensure_ascii=False, indent=2))
        print("[Result] status=success")
        return 0

    except Exception as error:
        print("====== Compare Before After Filter Manual Failed ======")
        print(f"[Error Type] {error.__class__.__name__}")
        print(f"[Error Message] {error}")
        return 1

    finally:
        if dense_tool is not None and hasattr(dense_tool, "close"):
            dense_tool.close()


if __name__ == "__main__":
    raise SystemExit(main())
