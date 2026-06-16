from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "candidate_pool_reports"
)

CANDIDATE_POOL_REPORT_PATH = (
    REPORT_DIR
    / "candidate_pool_compare.json"
)

QUERY_COVERAGE_REPORT_PATH = (
    REPORT_DIR
    / "query_coverage_10k.json"
)

SUMMARY_REPORT_PATH = (
    REPORT_DIR
    / "candidate_pool_summary.json"
)


POOL_SIZES = [20, 50, 100]
DISPLAY_TOP_K = 5


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)

    return json.loads(path.read_text(encoding="utf-8"))


def get_pool_report_map(
    candidate_query_report: Dict[str, Any],
) -> Dict[int, Dict[str, Any]]:
    result: Dict[int, Dict[str, Any]] = {}

    for item in candidate_query_report.get("pool_reports") or []:
        pool_size = int(item.get("pool_size"))
        result[pool_size] = item

    return result


def get_kept_count(
    pool_report_map: Dict[int, Dict[str, Any]],
    pool_size: int,
) -> int:
    item = pool_report_map.get(pool_size) or {}
    return int(item.get("kept_count_after_filter") or 0)


def get_top_filter_reasons(
    pool_report_map: Dict[int, Dict[str, Any]],
    pool_size: int,
    limit: int = 5,
) -> Dict[str, int]:
    item = pool_report_map.get(pool_size) or {}
    reason_counts = item.get("filter_reason_counts") or {}

    sorted_items = sorted(
        reason_counts.items(),
        key=lambda x: x[1],
        reverse=True,
    )

    return dict(sorted_items[:limit])


def get_after_filter_top5_titles(
    pool_report_map: Dict[int, Dict[str, Any]],
    pool_size: int,
) -> List[str]:
    item = pool_report_map.get(pool_size) or {}
    top5 = item.get("after_filter_top5") or []

    titles: List[str] = []

    for x in top5:
        title = x.get("product_title")
        if title:
            titles.append(str(title))

    return titles


def judge_query(
    top20_kept: int,
    top50_kept: int,
    top100_kept: int,
    primary_title_coverage_count: int,
    primary_product_text_coverage_count: int,
) -> Dict[str, Any]:
    """
    这里是人工诊断式规则，不是线上策略，也不是 NDCG 评测。

    分类含义：
    1. already_good：
       Top20 过滤后已经足够展示 Top5。

    2. pool_too_small：
       Top20 不足，但扩大到 Top50 或 Top100 后能达到 Top5。
       说明候选池扩大对这个 query 有直接帮助。

    3. library_coverage_limited：
       扩大到 Top100 后仍然不足 Top5，并且 10k 标题覆盖也偏低。
       说明当前 10k 小库很可能缺少足够商品，不应继续盲目调规则。

    4. filter_too_strict：
       10k 库中标题或 product_text 有明显覆盖，但 Top100 过滤后仍然为空。
       说明过滤规则可能过严，或者召回结果没有命中已有商品，需要人工检查。

    5. retrieval_or_filter_need_manual_check：
       不完全符合上面几类，保守标记为需要人工检查。
       这类通常不是本阶段的主要结论，但要避免硬贴标签。
    """
    if top20_kept >= DISPLAY_TOP_K:
        return {
            "judgment": "already_good",
            "reason": "Top20 过滤后保留数已经达到展示 Top5 的要求。",
        }

    if top20_kept < DISPLAY_TOP_K and (
        top50_kept >= DISPLAY_TOP_K or top100_kept >= DISPLAY_TOP_K
    ):
        return {
            "judgment": "pool_too_small",
            "reason": "Top20 不足，但扩大到 Top50 或 Top100 后达到 Top5，说明候选池扩大有效。",
        }

    if top100_kept < DISPLAY_TOP_K and primary_title_coverage_count <= DISPLAY_TOP_K:
        return {
            "judgment": "library_coverage_limited",
            "reason": "Top100 后仍不足 Top5，且 10k 标题覆盖数偏低，优先怀疑商品库覆盖不足。",
        }

    if (
        top100_kept == 0
        and primary_title_coverage_count > DISPLAY_TOP_K
    ):
        return {
            "judgment": "filter_too_strict",
            "reason": "10k 标题中有一定覆盖，但 Top100 过滤后为空，过滤规则可能过严。",
        }

    if (
        top100_kept == 0
        and primary_product_text_coverage_count > DISPLAY_TOP_K
    ):
        return {
            "judgment": "filter_too_strict",
            "reason": "10k product_text 中有一定覆盖，但 Top100 过滤后为空，需要检查过滤规则或召回命中。",
        }

    return {
        "judgment": "retrieval_or_filter_need_manual_check",
        "reason": "该 query 不完全符合自动分类规则，需要结合样例标题人工判断。",
    }


def build_summary(
    candidate_pool_report: Dict[str, Any],
    coverage_report: Dict[str, Any],
) -> Dict[str, Any]:
    coverage_by_query = {
        item["query"]: item
        for item in coverage_report.get("query_reports") or []
    }

    summary_items: List[Dict[str, Any]] = []

    for candidate_item in candidate_pool_report.get("query_reports") or []:
        query = candidate_item["query"]
        coverage_item = coverage_by_query.get(query) or {}

        pool_report_map = get_pool_report_map(candidate_item)

        top20_kept = get_kept_count(pool_report_map, 20)
        top50_kept = get_kept_count(pool_report_map, 50)
        top100_kept = get_kept_count(pool_report_map, 100)

        primary_title_coverage_count = int(
            coverage_item.get("primary_title_coverage_count") or 0
        )
        primary_product_text_coverage_count = int(
            coverage_item.get("primary_product_text_coverage_count") or 0
        )

        judgment_info = judge_query(
            top20_kept=top20_kept,
            top50_kept=top50_kept,
            top100_kept=top100_kept,
            primary_title_coverage_count=primary_title_coverage_count,
            primary_product_text_coverage_count=primary_product_text_coverage_count,
        )

        summary_items.append(
            {
                "query": query,
                "top20_kept_after_filter": top20_kept,
                "top50_kept_after_filter": top50_kept,
                "top100_kept_after_filter": top100_kept,
                "primary_rule_name": coverage_item.get("primary_rule_name"),
                "title_coverage_count_in_10k": primary_title_coverage_count,
                "product_text_coverage_count_in_10k": primary_product_text_coverage_count,
                "judgment": judgment_info["judgment"],
                "judgment_reason": judgment_info["reason"],
                "top100_filter_reason_counts_top5": get_top_filter_reasons(
                    pool_report_map=pool_report_map,
                    pool_size=100,
                    limit=5,
                ),
                "top100_after_filter_top5_titles": get_after_filter_top5_titles(
                    pool_report_map=pool_report_map,
                    pool_size=100,
                ),
            }
        )

    judgment_counts: Dict[str, int] = {}

    for item in summary_items:
        judgment = item["judgment"]
        judgment_counts[judgment] = judgment_counts.get(judgment, 0) + 1

    grouped_queries: Dict[str, List[str]] = {}

    for item in summary_items:
        judgment = item["judgment"]
        grouped_queries.setdefault(judgment, []).append(item["query"])

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "input_reports": {
            "candidate_pool_report_path": str(CANDIDATE_POOL_REPORT_PATH),
            "query_coverage_report_path": str(QUERY_COVERAGE_REPORT_PATH),
        },
        "config": {
            "pool_sizes": POOL_SIZES,
            "display_top_k": DISPLAY_TOP_K,
            "summary_report_path": str(SUMMARY_REPORT_PATH),
        },
        "query_summaries": summary_items,
        "overall_summary": {
            "query_count": len(summary_items),
            "judgment_counts": judgment_counts,
            "grouped_queries": grouped_queries,
            "report_path": str(SUMMARY_REPORT_PATH),
        },
    }


def print_table(summary_items: List[Dict[str, Any]]) -> None:
    print("====== Candidate Pool Summary Table ======")

    header = [
        "query",
        "top20",
        "top50",
        "top100",
        "title_cov_10k",
        "text_cov_10k",
        "judgment",
    ]

    print("\t".join(header))

    for item in summary_items:
        row = [
            item["query"],
            str(item["top20_kept_after_filter"]),
            str(item["top50_kept_after_filter"]),
            str(item["top100_kept_after_filter"]),
            str(item["title_coverage_count_in_10k"]),
            str(item["product_text_coverage_count_in_10k"]),
            item["judgment"],
        ]
        print("\t".join(row))


def main() -> int:
    try:
        print("====== Summarize Candidate Pool Experiment ======")

        candidate_pool_report = load_json(CANDIDATE_POOL_REPORT_PATH)
        coverage_report = load_json(QUERY_COVERAGE_REPORT_PATH)

        summary_report = build_summary(
            candidate_pool_report=candidate_pool_report,
            coverage_report=coverage_report,
        )

        REPORT_DIR.mkdir(parents=True, exist_ok=True)

        SUMMARY_REPORT_PATH.write_text(
            json.dumps(summary_report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print_table(summary_report["query_summaries"])

        print()
        print("====== Overall Summary ======")
        print(
            json.dumps(
                summary_report["overall_summary"],
                ensure_ascii=False,
                indent=2,
            )
        )

        print("=" * 120)
        print("[Result] status=success")
        print(f"[Result] report_path={SUMMARY_REPORT_PATH}")

        return 0

    except Exception as exc:
        print("=" * 120)
        print("[Result] status=failed")
        print(f"[Error] {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
