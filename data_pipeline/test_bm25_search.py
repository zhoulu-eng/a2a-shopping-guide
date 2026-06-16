from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

from tools.bm25_tool import BM25Tool


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_INDEX_DIR = (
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

    text = " ".join(text.split())

    return text


def get_payload_value(payload: Dict[str, Any], *keys: str) -> str:
    for key in keys:
        if key in payload:
            value = clean_text(payload.get(key))
            if value:
                return value
    return ""


def shorten(text: str, max_len: int = 120) -> str:
    text = clean_text(text)
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def print_result(query: str, results: List[Dict[str, Any]]) -> None:
    print("=" * 100)
    print(f"QUERY: {query}")
    print("=" * 100)

    if not results:
        print("[No BM25 results]")
        print()
        return

    for rank, item in enumerate(results, start=1):
        payload = item.get("payload") or {}

        product_id = get_payload_value(payload, "product_id")
        title = get_payload_value(payload, "product_title", "title")
        brand = get_payload_value(payload, "product_brand", "brand")
        color = get_payload_value(payload, "product_color", "color")

        print(f"rank       = {rank}")
        print(f"score      = {item.get('score')}")
        print(f"id         = {item.get('id')}")
        print(f"product_id = {product_id}")
        print(f"title      = {shorten(title)}")
        print(f"brand      = {brand}")
        print(f"color      = {color}")
        print("-" * 100)

    print()


def main() -> int:
    try:
        print("====== BM25 Manual Diagnostics Search ======")
        print(f"[Index] Loading BM25 index from: {DEFAULT_INDEX_DIR}")

        bm25_tool = BM25Tool.load(DEFAULT_INDEX_DIR)

        print(f"[Index] Loaded products: {bm25_tool.count()}")
        print(f"[Index] Metadata: {bm25_tool.metadata}")
        print()

        for query in MANUAL_QUERIES:
            results = bm25_tool.search(query=query, top_k=5)
            print_result(query=query, results=results)

        print("====== BM25 Manual Diagnostics Finished ======")
        return 0

    except Exception as e:
        print("====== BM25 Manual Diagnostics Failed ======")
        print(f"[Error] type={type(e).__name__}")
        print(f"[Error] message={e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
