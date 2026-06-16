from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

from tools.bm25_tool import BM25Tool
from tools.embedding_provider import get_embedding_provider
from tools.fusion_tool import fuse_by_rrf
from tools.post_filter_tool import filter_candidates
from tools.qdrant_tool import QdrantTool


DEFAULT_EVAL_SET_PATH = Path("data/processed/eval/lightweight_eval_queries_10k.jsonl")
DEFAULT_BM25_INDEX_DIR = Path("data/processed/bm25_index")
DEFAULT_REPORT_DIR = Path("artifacts/eval_reports")


SearchResult = Dict[str, Any]


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return default

    if math.isnan(score) or math.isinf(score):
        return default

    return score


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Eval set not found: {path}")

    records: List[Dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_no}: {exc}") from exc

            if not isinstance(record, dict):
                raise ValueError(f"Invalid record at line {line_no}: expected dict")

            records.append(record)

    return records


def _get_payload(item: SearchResult) -> Dict[str, Any]:
    payload = item.get("payload") or {}
    if isinstance(payload, dict):
        return payload
    return {}


def _get_product_id(item: SearchResult) -> str:
    payload = _get_payload(item)

    product_id = payload.get("product_id")
    if product_id is not None and str(product_id).strip():
        return str(product_id).strip()

    item_id = item.get("id")
    if item_id is not None:
        return str(item_id).strip()

    return ""


def _dedupe_by_product_id(results: List[SearchResult]) -> List[SearchResult]:
    seen = set()
    deduped: List[SearchResult] = []

    for item in results or []:
        product_id = _get_product_id(item)

        if not product_id:
            continue

        if product_id in seen:
            continue

        seen.add(product_id)
        deduped.append(item)

    return deduped


def _judgments_to_relevance(record: Dict[str, Any]) -> Dict[str, int]:
    relevance: Dict[str, int] = {}

    judgments = record.get("judgments", []) or []

    for item in judgments:
        if not isinstance(item, dict):
            continue

        product_id = item.get("product_id")
        if product_id is None:
            continue

        rel = int(item.get("relevance", 0) or 0)
        relevance[str(product_id)] = rel

    return relevance


def _positive_product_ids(
    relevance: Dict[str, int],
    positive_threshold: int,
) -> set[str]:
    return {
        product_id
        for product_id, rel in relevance.items()
        if int(rel) >= positive_threshold
    }


def _dcg(rels: List[int]) -> float:
    score = 0.0

    for idx, rel in enumerate(rels, start=1):
        gain = (2 ** int(rel)) - 1
        discount = math.log2(idx + 1)
        score += gain / discount

    return score


def _metrics_at_k(
    retrieved_product_ids: List[str],
    relevance: Dict[str, int],
    positive_threshold: int,
    k: int,
) -> Dict[str, float]:
    if k <= 0:
        raise ValueError("k must be greater than 0.")

    positive_ids = _positive_product_ids(
        relevance=relevance,
        positive_threshold=positive_threshold,
    )

    top_ids = retrieved_product_ids[:k]

    hit_count = sum(1 for product_id in top_ids if product_id in positive_ids)

    recall = (
        hit_count / len(positive_ids)
        if positive_ids
        else 0.0
    )

    precision = hit_count / k

    hit = 1.0 if hit_count > 0 else 0.0

    ranked_rels = [
        int(relevance.get(product_id, 0) or 0)
        for product_id in top_ids
    ]

    dcg_value = _dcg(ranked_rels)

    ideal_rels = sorted(
        [int(rel) for rel in relevance.values()],
        reverse=True,
    )[:k]

    idcg_value = _dcg(ideal_rels)

    ndcg = (
        dcg_value / idcg_value
        if idcg_value > 0
        else 0.0
    )

    return {
        "recall": recall,
        "precision": precision,
        "hit": hit,
        "ndcg": ndcg,
    }


def _evaluate_result_list(
    results: List[SearchResult],
    relevance: Dict[str, int],
    positive_threshold: int,
    ks: List[int],
) -> Dict[str, Any]:
    deduped = _dedupe_by_product_id(results)

    retrieved_product_ids = [
        _get_product_id(item)
        for item in deduped
        if _get_product_id(item)
    ]

    metrics = {}

    for k in ks:
        metrics[f"recall@{k}"] = 0.0
        metrics[f"precision@{k}"] = 0.0
        metrics[f"hit@{k}"] = 0.0
        metrics[f"ndcg@{k}"] = 0.0

        one = _metrics_at_k(
            retrieved_product_ids=retrieved_product_ids,
            relevance=relevance,
            positive_threshold=positive_threshold,
            k=k,
        )

        metrics[f"recall@{k}"] = one["recall"]
        metrics[f"precision@{k}"] = one["precision"]
        metrics[f"hit@{k}"] = one["hit"]
        metrics[f"ndcg@{k}"] = one["ndcg"]

    return {
        "retrieved_count": len(retrieved_product_ids),
        "top_product_ids": retrieved_product_ids[: max(ks)],
        "metrics": metrics,
    }


def _search_dense(
    query: str,
    embedding_provider: Any,
    qdrant: QdrantTool,
    pool_size: int,
) -> List[SearchResult]:
    query_vector = embedding_provider.embed_text(query, text_type="query")
    return qdrant.search(query_vector=query_vector, top_k=pool_size)


def _search_bm25(
    query: str,
    bm25: BM25Tool,
    pool_size: int,
) -> List[SearchResult]:
    return bm25.search(query=query, top_k=pool_size)


def _safe_post_filter(
    query: str,
    results: List[SearchResult],
    pool_size: int,
) -> Tuple[List[SearchResult], Optional[str], Dict[str, Any]]:
    try:
        filter_result = filter_candidates(
            query=query,
            candidates=results,
            top_k=pool_size,
            mode="hard",
        )

        kept = filter_result.get("kept", []) or []
        summary = filter_result.get("summary", {}) or {}

        return kept, None, summary

    except Exception as exc:
        return [], repr(exc), {
            "input_count": len(results or []),
            "kept_count": 0,
            "filtered_count": len(results or []),
        }


def _average_metrics(
    per_query_results: List[Dict[str, Any]],
    methods: List[str],
    ks: List[int],
) -> Dict[str, Any]:
    aggregate: Dict[str, Any] = {}

    metric_names = []

    for k in ks:
        metric_names.extend(
            [
                f"recall@{k}",
                f"precision@{k}",
                f"hit@{k}",
                f"ndcg@{k}",
            ]
        )

    for method in methods:
        method_values = {
            metric: []
            for metric in metric_names
        }

        retrieved_counts = []
        error_count = 0

        for record in per_query_results:
            method_result = record.get("methods", {}).get(method, {})

            if method_result.get("error"):
                error_count += 1

            retrieved_counts.append(
                int(method_result.get("retrieved_count", 0) or 0)
            )

            metrics = method_result.get("metrics", {}) or {}

            for metric in metric_names:
                method_values[metric].append(
                    _safe_float(metrics.get(metric), default=0.0)
                )

        aggregate[method] = {
            "query_count": len(per_query_results),
            "error_count": error_count,
            "avg_retrieved_count": (
                round(sum(retrieved_counts) / len(retrieved_counts), 6)
                if retrieved_counts
                else 0.0
            ),
            "metrics": {
                metric: (
                    round(sum(values) / len(values), 6)
                    if values
                    else 0.0
                )
                for metric, values in method_values.items()
            },
        }

    return aggregate


def _print_summary_table(
    aggregate: Dict[str, Any],
    ks: List[int],
) -> None:
    print("====== Metrics Summary ======")

    methods = list(aggregate.keys())

    for k in ks:
        print("-" * 100)
        print(f"K = {k}")
        print(
            f"{'method':<24}"
            f"{'recall@'+str(k):>12}"
            f"{'ndcg@'+str(k):>12}"
            f"{'hit@'+str(k):>12}"
            f"{'avg_cnt':>12}"
            f"{'errors':>10}"
        )

        for method in methods:
            item = aggregate[method]
            metrics = item["metrics"]

            print(
                f"{method:<24}"
                f"{metrics.get(f'recall@{k}', 0.0):>12.6f}"
                f"{metrics.get(f'ndcg@{k}', 0.0):>12.6f}"
                f"{metrics.get(f'hit@{k}', 0.0):>12.6f}"
                f"{item.get('avg_retrieved_count', 0.0):>12.2f}"
                f"{item.get('error_count', 0):>10}"
            )


def _write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--eval-set-path",
        type=str,
        default=str(DEFAULT_EVAL_SET_PATH),
    )
    parser.add_argument(
        "--bm25-index-dir",
        type=str,
        default=str(DEFAULT_BM25_INDEX_DIR),
    )
    parser.add_argument(
        "--report-dir",
        type=str,
        default=str(DEFAULT_REPORT_DIR),
    )
    parser.add_argument(
        "--pool-size",
        type=int,
        default=100,
        help="Candidate pool size for each retrieval method before calculating metrics.",
    )
    parser.add_argument(
        "--ks",
        type=str,
        default="10,20,50",
        help="Comma separated K values, e.g. 10,20,50.",
    )
    parser.add_argument(
        "--positive-threshold",
        type=int,
        default=2,
        help="Default 2 means E/S are positive for Recall.",
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=0,
        help="0 means use all queries from eval set.",
    )

    return parser.parse_args()


def main() -> int:
    load_dotenv()

    args = parse_args()

    eval_set_path = Path(args.eval_set_path)
    bm25_index_dir = Path(args.bm25_index_dir)
    report_dir = Path(args.report_dir)

    _ensure_dir(report_dir)

    ks = [
        int(x.strip())
        for x in str(args.ks).split(",")
        if x.strip()
    ]

    if not ks:
        raise ValueError("--ks must not be empty.")

    max_k = max(ks)

    if args.pool_size < max_k:
        raise ValueError(
            f"--pool-size must be >= max ks. pool_size={args.pool_size}, max_k={max_k}"
        )

    print("====== Lightweight Retrieval Metrics Evaluation ======")
    print(f"[Config] eval_set_path = {eval_set_path}")
    print(f"[Config] bm25_index_dir = {bm25_index_dir}")
    print(f"[Config] report_dir = {report_dir}")
    print(f"[Config] pool_size = {args.pool_size}")
    print(f"[Config] ks = {ks}")
    print(f"[Config] positive_threshold = {args.positive_threshold}")
    print(f"[Config] rrf_k = {args.rrf_k}")
    print(f"[Env] EMBEDDING_PROVIDER = {os.getenv('EMBEDDING_PROVIDER')}")
    print(f"[Env] EMBEDDING_MODEL = {os.getenv('EMBEDDING_MODEL')}")
    print(f"[Env] EMBEDDING_DIM = {os.getenv('EMBEDDING_DIM')}")
    print(f"[Env] QDRANT_COLLECTION = {os.getenv('QDRANT_COLLECTION')}")

    eval_records = _read_jsonl(eval_set_path)

    if args.max_queries and args.max_queries > 0:
        eval_records = eval_records[: args.max_queries]

    print(f"[Data] eval_query_count = {len(eval_records)}")

    if not eval_records:
        print("[Result] status=failed")
        print("[Reason] eval set is empty")
        return 1

    print("[Init] Loading embedding provider")
    embedding_provider = get_embedding_provider()

    print("[Init] Loading Qdrant")
    qdrant = QdrantTool()
    qdrant_info = qdrant.get_collection_info()
    print(f"[Qdrant] {json.dumps(qdrant_info, ensure_ascii=False)}")

    print("[Init] Loading BM25 index")
    bm25 = BM25Tool.load(bm25_index_dir)
    print(f"[BM25] count = {bm25.count()}")
    print(f"[BM25] metadata = {json.dumps(bm25.metadata, ensure_ascii=False)}")

    methods = [
        "dense_dashscope",
        "bm25",
        "rrf_fusion",
        "rrf_fusion_post_filter",
    ]

    per_query_results: List[Dict[str, Any]] = []

    started_at = time.perf_counter()

    try:
        for idx, record in enumerate(eval_records, start=1):
            query = str(record.get("query", "")).strip()
            query_id = record.get("query_id")

            relevance = _judgments_to_relevance(record)
            positive_ids = _positive_product_ids(
                relevance=relevance,
                positive_threshold=args.positive_threshold,
            )

            print(
                f"[Eval] {idx}/{len(eval_records)} | "
                f"query_id={query_id} | "
                f"positive={len(positive_ids)} | "
                f"query={query}"
            )

            query_result: Dict[str, Any] = {
                "query_id": query_id,
                "query": query,
                "positive_count": len(positive_ids),
                "judged_count": len(relevance),
                "methods": {},
            }

            dense_results: List[SearchResult] = []
            bm25_results: List[SearchResult] = []
            rrf_results: List[SearchResult] = []
            post_filter_results: List[SearchResult] = []

            dense_error = None
            bm25_error = None
            rrf_error = None
            post_filter_error = None
            post_filter_summary: Dict[str, Any] = {}

            try:
                dense_results = _search_dense(
                    query=query,
                    embedding_provider=embedding_provider,
                    qdrant=qdrant,
                    pool_size=args.pool_size,
                )
            except Exception as exc:
                dense_error = repr(exc)
                dense_results = []

            try:
                bm25_results = _search_bm25(
                    query=query,
                    bm25=bm25,
                    pool_size=args.pool_size,
                )
            except Exception as exc:
                bm25_error = repr(exc)
                bm25_results = []

            try:
                rrf_results = fuse_by_rrf(
                    dense_results=dense_results,
                    bm25_results=bm25_results,
                    top_k=args.pool_size,
                    k=args.rrf_k,
                    dense_weight=1.0,
                    bm25_weight=1.0,
                )
            except Exception as exc:
                rrf_error = repr(exc)
                rrf_results = []

            post_filter_results, post_filter_error, post_filter_summary = _safe_post_filter(
                query=query,
                results=rrf_results,
                pool_size=args.pool_size,
            )

            method_to_results = {
                "dense_dashscope": dense_results,
                "bm25": bm25_results,
                "rrf_fusion": rrf_results,
                "rrf_fusion_post_filter": post_filter_results,
            }

            method_to_error = {
                "dense_dashscope": dense_error,
                "bm25": bm25_error,
                "rrf_fusion": rrf_error,
                "rrf_fusion_post_filter": post_filter_error,
            }

            for method in methods:
                evaluation = _evaluate_result_list(
                    results=method_to_results[method],
                    relevance=relevance,
                    positive_threshold=args.positive_threshold,
                    ks=ks,
                )

                query_result["methods"][method] = {
                    "error": method_to_error[method],
                    "retrieved_count": evaluation["retrieved_count"],
                    "top_product_ids": evaluation["top_product_ids"],
                    "metrics": evaluation["metrics"],
                }

                if method == "rrf_fusion_post_filter":
                    query_result["methods"][method]["filter_summary"] = post_filter_summary

            per_query_results.append(query_result)

    finally:
        try:
            qdrant.close()
        except Exception:
            pass

    elapsed_sec = round(time.perf_counter() - started_at, 4)

    aggregate = _average_metrics(
        per_query_results=per_query_results,
        methods=methods,
        ks=ks,
    )

    report = {
        "status": "success",
        "purpose": "Lightweight offline evaluation for retrieval methods on the 10k product library.",
        "config": {
            "eval_set_path": str(eval_set_path),
            "bm25_index_dir": str(bm25_index_dir),
            "pool_size": args.pool_size,
            "ks": ks,
            "positive_threshold": args.positive_threshold,
            "positive_definition": "ESCI labels E/S are treated as positive for Recall.",
            "ndcg_relevance": "E=3, S=2, C=1, I=0",
            "rrf_k": args.rrf_k,
            "max_queries": args.max_queries,
        },
        "environment": {
            "EMBEDDING_PROVIDER": os.getenv("EMBEDDING_PROVIDER"),
            "EMBEDDING_MODEL": os.getenv("EMBEDDING_MODEL"),
            "EMBEDDING_DIM": os.getenv("EMBEDDING_DIM"),
            "QDRANT_COLLECTION": os.getenv("QDRANT_COLLECTION"),
        },
        "qdrant": qdrant_info,
        "bm25": {
            "count": bm25.count(),
            "metadata": bm25.metadata,
        },
        "query_count": len(per_query_results),
        "elapsed_sec": elapsed_sec,
        "methods": aggregate,
        "notes": [
            "Dense retrieval uses the current DashScope embedding provider and Qdrant collection.",
            "BM25 retrieval uses the prebuilt BM25 index over the same 10k product library.",
            "RRF fusion combines Dense and BM25 by reciprocal rank fusion.",
            "PostFilter is a rule-based hard filter; it may reduce recall on noisy or unseen queries.",
            "This is a lightweight offline evaluation for project demonstration, not a full production benchmark.",
        ],
    }

    summary_path = report_dir / "retrieval_metrics_lightweight.json"
    per_query_path = report_dir / "retrieval_metrics_lightweight_per_query.jsonl"

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    _write_jsonl(per_query_path, per_query_results)

    _print_summary_table(aggregate=aggregate, ks=ks)

    print("[Output]")
    print(f"summary_path   = {summary_path}")
    print(f"per_query_path = {per_query_path}")
    print(f"[Timing] elapsed_sec = {elapsed_sec}")
    print("[Result] status=success")
    print("====== Lightweight Retrieval Metrics Evaluation Finished ======")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())