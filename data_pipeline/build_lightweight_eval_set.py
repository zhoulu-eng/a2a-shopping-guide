from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


DEFAULT_DATA_DIR = Path("data/processed/esci_us_small")
DEFAULT_OUTPUT_DIR = Path("data/processed/eval")
DEFAULT_REPORT_DIR = Path("artifacts/eval_reports")


RELEVANCE_MAP = {
    "E": 3,
    "S": 2,
    "C": 1,
    "I": 0,
    "exact": 3,
    "substitute": 2,
    "complement": 1,
    "irrelevant": 0,
}


def _normalize_label(label: Any) -> str:
    if label is None:
        return ""

    text = str(label).strip()

    if not text:
        return ""

    return text


def _label_to_relevance(label: Any) -> int:
    normalized = _normalize_label(label)

    if normalized in RELEVANCE_MAP:
        return RELEVANCE_MAP[normalized]

    upper = normalized.upper()
    if upper in RELEVANCE_MAP:
        return RELEVANCE_MAP[upper]

    lower = normalized.lower()
    if lower in RELEVANCE_MAP:
        return RELEVANCE_MAP[lower]

    return 0


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _load_data(data_dir: Path) -> Dict[str, pd.DataFrame]:
    products_path = data_dir / "products.parquet"
    queries_path = data_dir / "queries.parquet"
    pairs_path = data_dir / "query_product_pairs.parquet"

    if not products_path.exists():
        raise FileNotFoundError(f"products.parquet not found: {products_path}")

    if not queries_path.exists():
        raise FileNotFoundError(f"queries.parquet not found: {queries_path}")

    if not pairs_path.exists():
        raise FileNotFoundError(f"query_product_pairs.parquet not found: {pairs_path}")

    products = pd.read_parquet(products_path)
    queries = pd.read_parquet(queries_path)
    pairs = pd.read_parquet(pairs_path)

    return {
        "products": products,
        "queries": queries,
        "pairs": pairs,
    }


def _select_indexed_products(
    products: pd.DataFrame,
    indexed_product_count: int,
) -> pd.DataFrame:
    """
    当前 DashScope Qdrant 索引用的是前 10000 个商品。

    为了和线上召回库保持一致，这里也取 qdrant_point_id 排序后的前 indexed_product_count 个商品。
    """
    required_columns = {"qdrant_point_id", "product_id"}

    missing_columns = required_columns - set(products.columns)
    if missing_columns:
        raise ValueError(f"products.parquet missing columns: {sorted(missing_columns)}")

    indexed_products = (
        products.sort_values("qdrant_point_id")
        .head(indexed_product_count)
        .copy()
    )

    indexed_products["product_id"] = indexed_products["product_id"].astype(str)

    return indexed_products


def _build_eval_records(
    pairs: pd.DataFrame,
    indexed_product_ids: set[str],
    split: str,
    max_queries: int,
    min_positive_per_query: int,
    positive_relevance_threshold: int,
    random_seed: int,
) -> List[Dict[str, Any]]:
    required_columns = {
        "query_id",
        "query",
        "product_id",
        "esci_label",
        "split",
    }

    missing_columns = required_columns - set(pairs.columns)
    if missing_columns:
        raise ValueError(f"query_product_pairs.parquet missing columns: {sorted(missing_columns)}")

    working = pairs.copy()
    working["product_id"] = working["product_id"].astype(str)
    working["query"] = working["query"].astype(str)
    working["esci_label"] = working["esci_label"].astype(str)
    working["relevance"] = working["esci_label"].map(_label_to_relevance)

    if split != "all":
        working = working[working["split"] == split].copy()

    working = working[working["product_id"].isin(indexed_product_ids)].copy()

    if working.empty:
        return []

    grouped_records: List[Dict[str, Any]] = []

    for (query_id, query), group in working.groupby(["query_id", "query"], sort=False):
        judgments = []

        label_counts = {
            "E": 0,
            "S": 0,
            "C": 0,
            "I": 0,
        }

        positive_count = 0

        for row in group.itertuples(index=False):
            label = _normalize_label(getattr(row, "esci_label"))
            relevance = int(getattr(row, "relevance"))

            label_upper = label.upper()
            if label_upper in label_counts:
                label_counts[label_upper] += 1

            if relevance >= positive_relevance_threshold:
                positive_count += 1

            judgments.append(
                {
                    "product_id": str(getattr(row, "product_id")),
                    "esci_label": label,
                    "relevance": relevance,
                }
            )

        if positive_count < min_positive_per_query:
            continue

        judgments = sorted(
            judgments,
            key=lambda x: (-int(x["relevance"]), x["product_id"]),
        )

        grouped_records.append(
            {
                "query_id": int(query_id),
                "query": str(query),
                "split": split,
                "positive_relevance_threshold": positive_relevance_threshold,
                "positive_count": positive_count,
                "judged_count_in_10k": len(judgments),
                "label_counts_in_10k": label_counts,
                "judgments": judgments,
            }
        )

    if not grouped_records:
        return []

    eval_df = pd.DataFrame(grouped_records)

    # 固定随机种子，保证每次构建出的评估 query 一致。
    eval_df = eval_df.sample(
        n=min(max_queries, len(eval_df)),
        random_state=random_seed,
    ).sort_values("query_id")

    return eval_df.to_dict(orient="records")


def _write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _build_summary(
    products: pd.DataFrame,
    queries: pd.DataFrame,
    pairs: pd.DataFrame,
    indexed_products: pd.DataFrame,
    eval_records: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    total_label_counts = {
        "E": 0,
        "S": 0,
        "C": 0,
        "I": 0,
    }

    total_judged_count = 0
    total_positive_count = 0

    judged_count_distribution = []
    positive_count_distribution = []

    for record in eval_records:
        label_counts = record.get("label_counts_in_10k", {}) or {}

        for label in total_label_counts:
            total_label_counts[label] += int(label_counts.get(label, 0) or 0)

        judged_count = int(record.get("judged_count_in_10k", 0) or 0)
        positive_count = int(record.get("positive_count", 0) or 0)

        total_judged_count += judged_count
        total_positive_count += positive_count

        judged_count_distribution.append(judged_count)
        positive_count_distribution.append(positive_count)

    summary = {
        "status": "success",
        "purpose": "Build a lightweight offline evaluation set for 10k product retrieval experiments.",
        "data": {
            "products_shape": list(products.shape),
            "queries_shape": list(queries.shape),
            "pairs_shape": list(pairs.shape),
            "indexed_product_count": int(len(indexed_products)),
        },
        "config": {
            "split": args.split,
            "max_queries": args.max_queries,
            "indexed_product_count": args.indexed_product_count,
            "min_positive_per_query": args.min_positive_per_query,
            "positive_relevance_threshold": args.positive_relevance_threshold,
            "random_seed": args.random_seed,
            "relevance_mapping": {
                "E": 3,
                "S": 2,
                "C": 1,
                "I": 0,
            },
        },
        "eval_set": {
            "query_count": len(eval_records),
            "total_judged_count_in_10k": total_judged_count,
            "total_positive_count": total_positive_count,
            "total_label_counts_in_10k": total_label_counts,
            "avg_judged_count_per_query": (
                round(total_judged_count / len(eval_records), 4)
                if eval_records
                else 0.0
            ),
            "avg_positive_count_per_query": (
                round(total_positive_count / len(eval_records), 4)
                if eval_records
                else 0.0
            ),
            "min_judged_count_per_query": (
                min(judged_count_distribution)
                if judged_count_distribution
                else 0
            ),
            "max_judged_count_per_query": (
                max(judged_count_distribution)
                if judged_count_distribution
                else 0
            ),
            "min_positive_count_per_query": (
                min(positive_count_distribution)
                if positive_count_distribution
                else 0
            ),
            "max_positive_count_per_query": (
                max(positive_count_distribution)
                if positive_count_distribution
                else 0
            ),
        },
        "notes": [
            "This eval set only keeps query-product judgments whose product_id appears in the current 10k product library.",
            "Recall metrics should usually treat E/S as positive by using positive_relevance_threshold=2.",
            "NDCG metrics can use graded relevance: E=3, S=2, C=1, I=0.",
            "This is a lightweight offline evaluation set for resume/project demonstration, not a full industrial benchmark.",
        ],
    }

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(DEFAULT_DATA_DIR),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
    )
    parser.add_argument(
        "--report-dir",
        type=str,
        default=str(DEFAULT_REPORT_DIR),
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "test", "all"],
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--indexed-product-count",
        type=int,
        default=10000,
    )
    parser.add_argument(
        "--min-positive-per-query",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--positive-relevance-threshold",
        type=int,
        default=2,
        help="Default 2 means E/S are positive for Recall. C is only weak relevance for NDCG.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    report_dir = Path(args.report_dir)

    _ensure_dir(output_dir)
    _ensure_dir(report_dir)

    print("====== Build Lightweight Eval Set ======")
    print(f"[Config] data_dir = {data_dir}")
    print(f"[Config] output_dir = {output_dir}")
    print(f"[Config] report_dir = {report_dir}")
    print(f"[Config] split = {args.split}")
    print(f"[Config] max_queries = {args.max_queries}")
    print(f"[Config] indexed_product_count = {args.indexed_product_count}")
    print(f"[Config] positive_relevance_threshold = {args.positive_relevance_threshold}")

    data = _load_data(data_dir)

    products = data["products"]
    queries = data["queries"]
    pairs = data["pairs"]

    print(f"[Data] products.shape = {products.shape}")
    print(f"[Data] queries.shape = {queries.shape}")
    print(f"[Data] pairs.shape = {pairs.shape}")

    indexed_products = _select_indexed_products(
        products=products,
        indexed_product_count=args.indexed_product_count,
    )

    indexed_product_ids = set(indexed_products["product_id"].astype(str).tolist())

    print(f"[Data] indexed_products = {len(indexed_product_ids)}")

    eval_records = _build_eval_records(
        pairs=pairs,
        indexed_product_ids=indexed_product_ids,
        split=args.split,
        max_queries=args.max_queries,
        min_positive_per_query=args.min_positive_per_query,
        positive_relevance_threshold=args.positive_relevance_threshold,
        random_seed=args.random_seed,
    )

    if not eval_records:
        print("[Result] status=failed")
        print("[Reason] No eval records built. Try --split all or lower --positive-relevance-threshold.")
        return 1

    output_path = output_dir / "lightweight_eval_queries_10k.jsonl"
    summary_path = report_dir / "lightweight_eval_set_summary.json"

    _write_jsonl(output_path, eval_records)

    summary = _build_summary(
        products=products,
        queries=queries,
        pairs=pairs,
        indexed_products=indexed_products,
        eval_records=eval_records,
        args=args,
    )

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("[Output]")
    print(f"eval_set_path = {output_path}")
    print(f"summary_path  = {summary_path}")

    print("[Summary]")
    print(json.dumps(summary["eval_set"], ensure_ascii=False, indent=2))

    print("[Sample Queries]")
    for idx, record in enumerate(eval_records[:10], start=1):
        print(
            f"{idx}. query_id={record['query_id']} | "
            f"positive_count={record['positive_count']} | "
            f"judged_count={record['judged_count_in_10k']} | "
            f"query={record['query']}"
        )

    print("[Result] status=success")
    print("====== Build Lightweight Eval Set Finished ======")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())