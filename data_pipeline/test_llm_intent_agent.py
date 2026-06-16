from __future__ import annotations

import json

from agents.intent_agent.intent_agent import IntentAgent


def _run_test() -> int:
    print("====== LLM IntentAgent Integration Test ======")

    agent = IntentAgent()

    queries = [
        "waterproof bluetooth shower speaker",
        "iphone 12 phone case",
        "wireless mouse laptop",
        "coffee grinder electric",
        "kids backpack school",
    ]

    failed = 0

    for query in queries:
        print("-" * 100)
        print(f"QUERY: {query}")

        result = agent.run({"query": query})

        print(json.dumps(result, ensure_ascii=False, indent=2))

        parser_info = result.get("parser", {})
        parser_mode = parser_info.get("mode")

        if not result.get("intent"):
            print("[FAIL] intent is empty")
            failed += 1

        if not isinstance(result.get("query_rewrites"), list):
            print("[FAIL] query_rewrites is not list")
            failed += 1

        if not isinstance(result.get("constraints"), dict):
            print("[FAIL] constraints is not dict")
            failed += 1

        if parser_mode != "llm_with_rule_merge":
            print(f"[WARN] parser mode is not llm_with_rule_merge: {parser_mode}")

        constraints = result.get("constraints", {})
        required_terms = constraints.get("required_terms", [])
        notes = constraints.get("notes", [])

        if not required_terms:
            print("[FAIL] constraints.required_terms is empty")
            failed += 1

        if "merged_with_llm_intent_parser" not in notes:
            print("[WARN] rule merge note not found")

    print("-" * 100)

    if failed > 0:
        print(f"[Result] status=failed, failed_count={failed}")
        return 1

    print("[Result] status=success")
    print("====== LLM IntentAgent Integration Test Passed ======")

    return 0


if __name__ == "__main__":
    raise SystemExit(_run_test())