from __future__ import annotations

import json
from collections import Counter
from typing import Any, Dict, List

from agents.intent_agent.intent_agent import IntentAgent
from agents.retrieval_agent.retrieval_agent import RetrievalAgent


def _get_payload(item: Dict[str, Any]) -> Dict[str, Any]:
    payload = item.get("payload", {})
    if isinstance(payload, dict):
        return payload
    return {}


def _print_top_results(results: List[Dict[str, Any]], top_n: int = 8) -> None:
    for idx, item in enumerate(results[:top_n], start=1):
        payload = _get_payload(item)

        product_id = payload.get("product_id")
        title = payload.get("product_title")
        score = item.get("score")
        query_used = item.get("query_used")

        print(
            f"{idx}. score={score} | product_id={product_id} | query_used={query_used}"
        )
        print(f"   title={title}")


def _run_test() -> int:
    print("====== LLM Intent + Retrieval Integration Test ======")

    intent_agent = IntentAgent()
    retrieval_agent = RetrievalAgent()

    queries = [
        "waterproof bluetooth shower speaker",
        "iphone 12 phone case",
        "wireless mouse laptop",
        "coffee grinder electric",
        "kids backpack school",
    ]

    failed = 0

    for query in queries:
        print("=" * 120)
        print(f"QUERY: {query}")

        intent_result = intent_agent.run({"query": query})

        parser_info = intent_result.get("parser", {})
        query_rewrites = intent_result.get("query_rewrites", [])

        print("-" * 100)
        print("Intent parser info:")
        print(json.dumps(parser_info, ensure_ascii=False, indent=2))

        print("-" * 100)
        print("Query rewrites used by RetrievalAgent, at most first 3:")
        for idx, rewrite in enumerate(query_rewrites[:3], start=1):
            print(f"{idx}. {rewrite}")

        if not query_rewrites:
            print("[FAIL] query_rewrites is empty")
            failed += 1
            continue

        retrieval_results = retrieval_agent.run(
            query=query,
            intent_data=intent_result,
            top_k=15,
        )

        print("-" * 100)
        print(f"Retrieval candidate_count = {len(retrieval_results)}")

        query_used_counter = Counter(
            item.get("query_used", "<missing>") for item in retrieval_results
        )

        print("query_used distribution:")
        for query_used, count in query_used_counter.items():
            print(f"- {query_used}: {count}")

        missing_query_used = [
            item for item in retrieval_results if not item.get("query_used")
        ]

        if missing_query_used:
            print("[FAIL] some retrieval items missing query_used")
            failed += 1

        print("-" * 100)
        print("Top retrieval results:")
        _print_top_results(retrieval_results, top_n=8)

    print("=" * 120)

    if failed > 0:
        print(f"[Result] status=failed, failed_count={failed}")
        return 1

    print("[Result] status=success")
    print("====== LLM Intent + Retrieval Integration Test Passed ======")

    return 0


if __name__ == "__main__":
    raise SystemExit(_run_test())