from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PRODUCTS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "esci_us_small"
    / "products.parquet"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "candidate_pool_reports"
)

REPORT_PATH = (
    REPORT_DIR
    / "query_coverage_10k.json"
)


ROW_LIMIT = 10000
SAMPLE_LIMIT = 10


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


QUERY_COVERAGE_RULES: Dict[str, Dict[str, Any]] = {
    "waterproof bluetooth shower speaker": {
        "primary_rule_name": "bluetooth + speaker",
        "rules": [
            {"name": "bluetooth + speaker", "terms": ["bluetooth", "speaker"]},
            {"name": "waterproof + speaker", "terms": ["waterproof", "speaker"]},
            {"name": "shower + speaker", "terms": ["shower", "speaker"]},
        ],
    },
    "lawn mower tire replacement": {
        "primary_rule_name": "lawn + mower + tire",
        "rules": [
            {"name": "lawn + mower + tire", "terms": ["lawn", "mower", "tire"]},
            {"name": "mower + tire", "terms": ["mower", "tire"]},
            {"name": "tire", "terms": ["tire"]},
        ],
    },
    "running shoes women lightweight": {
        "primary_rule_name": "running + shoe",
        "rules": [
            {"name": "running + shoe", "terms": ["running", "shoe"]},
            {"name": "women + shoe", "terms": ["women", "shoe"]},
            {"name": "lightweight + shoe", "terms": ["lightweight", "shoe"]},
        ],
    },
    "bluetooth adapter for pc": {
        "primary_rule_name": "bluetooth + adapter",
        "rules": [
            {"name": "bluetooth + adapter", "terms": ["bluetooth", "adapter"]},
            {"name": "bluetooth + dongle", "terms": ["bluetooth", "dongle"]},
            {"name": "pc + bluetooth", "terms": ["pc", "bluetooth"]},
        ],
    },
    "iphone 12 phone case": {
        "primary_rule_name": "iphone + 12 + case",
        "rules": [
            {"name": "iphone + 12 + case", "terms": ["iphone", "12", "case"]},
            {"name": "iphone + case", "terms": ["iphone", "case"]},
            {"name": "phone + case", "terms": ["phone", "case"]},
        ],
    },
    "coffee grinder electric": {
        "primary_rule_name": "coffee + grinder",
        "rules": [
            {"name": "coffee + grinder", "terms": ["coffee", "grinder"]},
            {"name": "grinder", "terms": ["grinder"]},
            {"name": "electric + grinder", "terms": ["electric", "grinder"]},
        ],
    },
    "dog chew toys aggressive chewers": {
        "primary_rule_name": "dog + chew",
        "rules": [
            {"name": "dog + chew", "terms": ["dog", "chew"]},
            {"name": "chew + toy", "terms": ["chew", "toy"]},
            {"name": "dog + toy", "terms": ["dog", "toy"]},
            {"name": "aggressive + chewer", "terms": ["aggressive", "chewer"]},
        ],
    },
    "wireless mouse laptop": {
        "primary_rule_name": "wireless + mouse",
        "rules": [
            {"name": "wireless + mouse", "terms": ["wireless", "mouse"]},
            {"name": "mouse", "terms": ["mouse"]},
            {"name": "laptop + mouse", "terms": ["laptop", "mouse"]},
        ],
    },
    "yoga mat non slip thick": {
        "primary_rule_name": "yoga + mat",
        "rules": [
            {"name": "yoga + mat", "terms": ["yoga", "mat"]},
            {"name": "non + slip + mat", "terms": ["non", "slip", "mat"]},
            {"name": "thick + mat", "terms": ["thick", "mat"]},
            {"name": "mat", "terms": ["mat"]},
        ],
    },
    "kids backpack school": {
        "primary_rule_name": "backpack",
        "rules": [
            {"name": "kids + backpack", "terms": ["kids", "backpack"]},
            {"name": "school + backpack", "terms": ["school", "backpack"]},
            {"name": "backpack", "terms": ["backpack"]},
        ],
    },
}


def clean_text(value: Any) -> str:
    if value is None:
        return ""

    text = str(value).strip()

    if text.lower() in {"nan", "none", "null"}:
        return ""

    return " ".join(text.split())


def normalize_text(value: Any) -> str:
    text = clean_text(value).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def has_word(normalized_text: str, word: str) -> bool:
    normalized_word = normalize_text(word)

    if not normalized_word:
        return False

    return re.search(
        rf"\b{re.escape(normalized_word)}\b",
        normalized_text,
    ) is not None


def match_all_terms(normalized_text: str, terms: List[str]) -> bool:
    return all(has_word(normalized_text, term) for term in terms)


def shorten(value: Any, max_len: int = 160) -> str:
    text = clean_text(value)

    if len(text) <= max_len:
        return text

    return text[: max_len - 3] + "..."


def get_column_text(row: pd.Series, column: str) -> str:
    if column not in row:
        return ""
    return clean_text(row.get(column))


def build_normalized_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    for col in ["product_title", "product_text"]:
        if col not in result.columns:
            result[col] = ""

        result[f"normalized_{col}"] = result[col].map(normalize_text)

    return result


def count_rule_matches(
    df: pd.DataFrame,
    normalized_column: str,
    terms: List[str],
) -> int:
    count = 0

    for text in df[normalized_column].tolist():
        if match_all_terms(text, terms):
            count += 1

    return count


def find_sample_items(
    df: pd.DataFrame,
    normalized_column: str,
    rules: List[Dict[str, Any]],
    preferred_rule_name: str,
    limit: int,
) -> List[Dict[str, Any]]:
    preferred_rules = [
        rule for rule in rules
        if rule.get("name") == preferred_rule_name
    ]

    fallback_rules = [
        rule for rule in rules
        if rule.get("name") != preferred_rule_name
    ]

    ordered_rules = preferred_rules + fallback_rules

    seen_product_ids = set()
    samples: List[Dict[str, Any]] = []

    for rule in ordered_rules:
        terms = rule.get("terms") or []
        rule_name = clean_text(rule.get("name"))

        for _, row in df.iterrows():
            normalized_text = clean_text(row.get(normalized_column))

            if not match_all_terms(normalized_text, terms):
                continue

            product_id = get_column_text(row, "product_id")
            if product_id in seen_product_ids:
                continue

            seen_product_ids.add(product_id)

            samples.append(
                {
                    "matched_rule": rule_name,
                    "product_id": product_id,
                    "product_title": shorten(
                        get_column_text(row, "product_title")
                    ),
                }
            )

            if len(samples) >= limit:
                return samples

    return samples


def analyze_one_query(
    query: str,
    df: pd.DataFrame,
) -> Dict[str, Any]:
    config = QUERY_COVERAGE_RULES[query]
    rules = config["rules"]
    primary_rule_name = config["primary_rule_name"]

    title_rule_counts: Dict[str, int] = {}
    product_text_rule_counts: Dict[str, int] = {}

    for rule in rules:
        rule_name = rule["name"]
        terms = rule["terms"]

        title_rule_counts[rule_name] = count_rule_matches(
            df=df,
            normalized_column="normalized_product_title",
            terms=terms,
        )

        product_text_rule_counts[rule_name] = count_rule_matches(
            df=df,
            normalized_column="normalized_product_text",
            terms=terms,
        )

    primary_title_coverage_count = int(
        title_rule_counts.get(primary_rule_name, 0)
    )

    primary_product_text_coverage_count = int(
        product_text_rule_counts.get(primary_rule_name, 0)
    )

    sample_items = find_sample_items(
        df=df,
        normalized_column="normalized_product_title",
        rules=rules,
        preferred_rule_name=primary_rule_name,
        limit=SAMPLE_LIMIT,
    )

    return {
        "query": query,
        "primary_rule_name": primary_rule_name,
        "primary_title_coverage_count": primary_title_coverage_count,
        "primary_product_text_coverage_count": primary_product_text_coverage_count,
        "title_rule_counts": title_rule_counts,
        "product_text_rule_counts": product_text_rule_counts,
        "sample_title_items": sample_items,
    }


def print_query_report(report: Dict[str, Any]) -> None:
    print("=" * 120)
    print(f"QUERY: {report['query']}")
    print(f"[Primary Rule] {report['primary_rule_name']}")
    print(
        "[Coverage] "
        f"title={report['primary_title_coverage_count']} | "
        f"product_text={report['primary_product_text_coverage_count']}"
    )

    print("[Title Rule Counts]")
    for name, count in report["title_rule_counts"].items():
        print(f"  {name}: {count}")

    print("[Product Text Rule Counts]")
    for name, count in report["product_text_rule_counts"].items():
        print(f"  {name}: {count}")

    print("[Sample Title Items]")
    samples = report.get("sample_title_items") or []

    if not samples:
        print("  [No title samples]")
        return

    for idx, item in enumerate(samples, start=1):
        print(
            f"  {idx}. "
            f"rule={item.get('matched_rule')} | "
            f"product_id={item.get('product_id')} | "
            f"title={item.get('product_title')}"
        )


def main() -> int:
    try:
        print("====== Check Query Coverage In 10k ======")
        print(f"[Data] products_path={PRODUCTS_PATH}")

        if not PRODUCTS_PATH.exists():
            raise FileNotFoundError(PRODUCTS_PATH)

        df_all = pd.read_parquet(PRODUCTS_PATH)
        df = df_all.head(ROW_LIMIT).copy()

        print(f"[Data] total_rows={len(df_all)}")
        print(f"[Data] rows_used={len(df)}")
        print(f"[Data] columns={list(df.columns)}")

        required_columns = [
            "product_id",
            "product_title",
            "product_text",
        ]

        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")

        df = build_normalized_columns(df)

        REPORT_DIR.mkdir(parents=True, exist_ok=True)

        query_reports: List[Dict[str, Any]] = []

        for query in MANUAL_QUERIES:
            query_report = analyze_one_query(query=query, df=df)
            query_reports.append(query_report)
            print_query_report(query_report)

        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "project_root": str(PROJECT_ROOT),
            "config": {
                "products_path": str(PRODUCTS_PATH),
                "row_limit": ROW_LIMIT,
                "rows_used": len(df),
                "sample_limit": SAMPLE_LIMIT,
                "report_path": str(REPORT_PATH),
            },
            "query_reports": query_reports,
            "overall_summary": {
                "query_count": len(query_reports),
                "rows_used": len(df),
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


if __name__ == "__main__":
    raise SystemExit(main())
