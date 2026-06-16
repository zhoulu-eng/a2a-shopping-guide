from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from agents.coordinator_agent.coordinator_agent import CoordinatorAgent


def _print_json(title: str, data: Any) -> None:
    print("-" * 100)
    print(title)
    print("-" * 100)
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _load_json_if_exists(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "_load_error": repr(exc),
            "_path": str(path),
        }

    if isinstance(raw, dict) and "data" in raw and isinstance(raw["data"], dict):
        return raw["data"]

    return raw


def main() -> int:
    print("====== Coordinator + Planner Pipeline Test ======")

    query = "iphone 12 phone case"

    print(f"[Query] {query}")

    coordinator = CoordinatorAgent()
    result = coordinator.run(query)

    task_id = result.get("task_id")
    artifacts_path = Path(str(result.get("artifacts_path")))

    print(f"[Task ID] {task_id}")
    print(f"[Artifacts Path] {artifacts_path}")

    trace = result.get("trace", [])

    _print_json("Trace", trace)

    if not artifacts_path.exists():
        print("[FAIL] artifacts_path does not exist")
        return 1

    files = sorted([p.name for p in artifacts_path.iterdir() if p.is_file()])

    _print_json("Artifact Files", files)

    required_files = [
        "intent_parse.json",
        "planner_after_intent.json",
        "retrieval_result.json",
        "planner_after_retrieval.json",
        "ranking_result.json",
        "critique.json",
        "planner_after_critic.json",
        "final_answer.md",
        "task_trace.json",
    ]

    missing_files = [
        name
        for name in required_files
        if name not in files
    ]

    if missing_files:
        print("[FAIL] Missing required artifact files:")
        for name in missing_files:
            print(f"  - {name}")
        return 1

    planner_after_intent = _load_json_if_exists(
        artifacts_path / "planner_after_intent.json"
    )
    retrieval_result = _load_json_if_exists(
        artifacts_path / "retrieval_result.json"
    )
    planner_after_retrieval = _load_json_if_exists(
        artifacts_path / "planner_after_retrieval.json"
    )
    critique = _load_json_if_exists(
        artifacts_path / "critique.json"
    )
    planner_after_critic = _load_json_if_exists(
        artifacts_path / "planner_after_critic.json"
    )

    _print_json("planner_after_intent", planner_after_intent)
    _print_json("retrieval_result_summary", {
        "top_k": retrieval_result.get("top_k"),
        "result_count": len(retrieval_result.get("results", []) or []),
    })
    _print_json("planner_after_retrieval", planner_after_retrieval)
    _print_json("critique_summary", {
        "critic_mode": critique.get("critic_mode"),
        "overall_status": critique.get("overall_status"),
        "pass_count": critique.get("pass_count"),
        "warn_count": critique.get("warn_count"),
        "llm_judge_summary": critique.get("llm_judge_summary"),
    })
    _print_json("planner_after_critic", planner_after_critic)

    planner_steps = [
        step
        for step in trace
        if step.get("agent") == "planner_agent"
    ]

    if len(planner_steps) < 3:
        print("[FAIL] Planner steps less than 3")
        print(f"planner_step_count = {len(planner_steps)}")
        return 1

    retrieval_top_k = planner_after_intent.get("retrieval_top_k")
    retrieval_saved_top_k = retrieval_result.get("top_k")

    if retrieval_top_k != retrieval_saved_top_k:
        print("[FAIL] Planner retrieval_top_k did not control retrieval_result top_k")
        print(f"planner retrieval_top_k = {retrieval_top_k}")
        print(f"retrieval_result top_k = {retrieval_saved_top_k}")
        return 1

    if critique.get("critic_mode") != "rule_and_llm_judge":
        print("[FAIL] Critic mode is not rule_and_llm_judge")
        print(f"critic_mode = {critique.get('critic_mode')}")
        return 1

    llm_judge_summary = critique.get("llm_judge_summary", {}) or {}
    if not llm_judge_summary.get("llm_used"):
        print("[WARN] LLM Judge was not used.")
        print(json.dumps(llm_judge_summary, ensure_ascii=False, indent=2))
    else:
        print("[PASS] LLM Judge was used by CriticAgent.")

    print("[PASS] Planner controlled retrieval_top_k.")
    print("[PASS] Planner artifacts were saved.")
    print("[PASS] Coordinator + Planner pipeline test completed.")
    print("[Result] status=success")
    print("====== Coordinator + Planner Pipeline Test Finished ======")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())