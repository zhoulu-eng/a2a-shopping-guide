from __future__ import annotations

from typing import Any, Dict, List, Optional

from a2a_core.artifact import Artifact


class PlannerAgent:
    """
    Planner Agent / Decision Policy

    作用：
    把原来固定的 Intent -> Retrieval -> Ranking -> Critic -> Guide
    升级为带条件分支的 Agent Workflow。

    当前 Planner 不调用 LLM，先用确定性策略做决策。
    这样更稳定，也更容易解释。

    它负责决定：
    1. 是否继续检索
    2. Retrieval top_k 用多少
    3. 是否启用 LLM Judge
    4. LLM Judge 审查多少个候选
    5. Critic 后是否需要追问
    6. Guide 是否可以直接生成回答
    """

    def __init__(self):
        self.name = "planner_agent"

    def _as_list(self, value: Any) -> List[Any]:
        if isinstance(value, list):
            return value
        if value is None:
            return []
        return [value]

    def _as_dict(self, value: Any) -> Dict[str, Any]:
        if isinstance(value, dict):
            return value
        return {}

    def _has_non_empty_dict(self, value: Any) -> bool:
        return bool(self._as_dict(value))

    def _has_non_empty_list(self, value: Any) -> bool:
        return bool(self._as_list(value))

    def _extract_constraints(self, intent_data: Dict[str, Any]) -> Dict[str, Any]:
        intent_data = intent_data or {}

        constraints = self._as_dict(intent_data.get("constraints"))
        model_constraints = self._as_dict(intent_data.get("model_constraints"))
        attribute_constraints = self._as_dict(intent_data.get("attribute_constraints"))
        price_constraints = self._as_dict(intent_data.get("price_constraints"))

        required_terms = self._as_list(intent_data.get("required_terms"))
        forbidden_terms = self._as_list(intent_data.get("forbidden_terms"))
        brand_constraints = self._as_list(intent_data.get("brand_constraints"))

        return {
            "constraints": constraints,
            "model_constraints": model_constraints,
            "attribute_constraints": attribute_constraints,
            "price_constraints": price_constraints,
            "required_terms": required_terms,
            "forbidden_terms": forbidden_terms,
            "brand_constraints": brand_constraints,
        }

    def _has_hard_constraints(self, intent_data: Dict[str, Any]) -> bool:
        extracted = self._extract_constraints(intent_data)

        if self._has_non_empty_dict(extracted["constraints"]):
            return True

        if self._has_non_empty_dict(extracted["model_constraints"]):
            return True

        if self._has_non_empty_dict(extracted["attribute_constraints"]):
            return True

        if self._has_non_empty_list(extracted["required_terms"]):
            return True

        if self._has_non_empty_list(extracted["forbidden_terms"]):
            return True

        if self._has_non_empty_list(extracted["brand_constraints"]):
            return True

        return False

    def _is_specific_product_query(self, intent_data: Dict[str, Any]) -> bool:
        intent_data = intent_data or {}

        product_type = str(intent_data.get("product_type") or "").strip()
        target_product = str(intent_data.get("target_product") or "").strip()
        category = str(intent_data.get("category") or "").strip()

        return bool(product_type or target_product or category)

    def plan_after_intent(
        self,
        query: str,
        intent_data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Intent 后决策。

        影响：
        - 是否继续检索
        - Retrieval top_k
        - 是否启用 LLM Judge
        - LLM Judge 审查候选数
        """
        intent_data = intent_data or {}

        need_clarification = bool(intent_data.get("need_clarification", False))
        has_hard_constraints = self._has_hard_constraints(intent_data)
        is_specific_product_query = self._is_specific_product_query(intent_data)

        reasons: List[str] = []

        if need_clarification:
            reasons.append("intent_agent_requires_clarification")

        if has_hard_constraints:
            reasons.append("query_has_hard_constraints")

        if is_specific_product_query:
            reasons.append("query_has_specific_product_intent")

        retrieval_top_k = 15

        # 有硬约束时扩大候选池，避免前 5 个里混入错品后没有足够安全商品。
        if has_hard_constraints:
            retrieval_top_k = 30

        # query 越具体，越需要 LLM Judge 审查型号、属性、类目是否匹配。
        use_llm_judge = True

        llm_judge_max_candidates = 5
        if has_hard_constraints:
            llm_judge_max_candidates = 8

        should_continue = not need_clarification

        return {
            "stage": "after_intent",
            "planner_mode": "rule_based_decision_policy",
            "should_continue": should_continue,
            "need_clarification": need_clarification,
            "retrieval_top_k": retrieval_top_k,
            "use_llm_judge": use_llm_judge,
            "llm_judge_max_candidates": llm_judge_max_candidates,
            "enable_post_filter": has_hard_constraints,
            "has_hard_constraints": has_hard_constraints,
            "is_specific_product_query": is_specific_product_query,
            "decision_reasons": reasons,
        }

    def plan_after_retrieval(
        self,
        query: str,
        intent_data: Dict[str, Any],
        retrieval_result: List[Dict[str, Any]],
        previous_plan: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Retrieval 后决策。

        影响：
        - 候选太少时，建议扩大候选池重试
        - 当前先只输出决策，不直接执行重试
        """
        previous_plan = previous_plan or {}
        retrieval_result = retrieval_result or []

        candidate_count = len(retrieval_result)
        current_top_k = int(previous_plan.get("retrieval_top_k", 15) or 15)

        should_retry_retrieval = False
        retry_top_k = current_top_k
        reasons: List[str] = []

        if candidate_count < 5:
            should_retry_retrieval = True
            retry_top_k = max(current_top_k * 2, 30)
            reasons.append("retrieval_candidate_count_too_low")

        return {
            "stage": "after_retrieval",
            "candidate_count": candidate_count,
            "should_retry_retrieval": should_retry_retrieval,
            "retry_top_k": retry_top_k,
            "decision_reasons": reasons,
        }

    def plan_after_critic(
        self,
        query: str,
        intent_data: Dict[str, Any],
        ranking_result: List[Dict[str, Any]],
        critique_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Critic 后决策。

        影响：
        - 是否允许 Guide 正常生成回答
        - 是否建议追问
        - 是否提示候选质量不足
        """
        ranking_result = ranking_result or []
        critique_result = critique_result or {}

        ranked_count = len(ranking_result)
        warn_count = int(critique_result.get("warn_count", 0) or 0)
        pass_count = int(critique_result.get("pass_count", 0) or 0)

        warn_ratio = warn_count / ranked_count if ranked_count else 0.0

        need_clarification = bool(critique_result.get("need_clarification", False))
        allow_guide_generation = True
        answer_mode = "normal_recommendation"
        reasons: List[str] = []

        if ranked_count == 0:
            allow_guide_generation = True
            answer_mode = "no_candidate_answer"
            need_clarification = True
            reasons.append("no_ranked_candidates")

        elif pass_count == 0:
            allow_guide_generation = True
            answer_mode = "no_safe_candidate_answer"
            need_clarification = True
            reasons.append("no_safe_candidates_after_critic")

        elif warn_ratio >= 0.5:
            allow_guide_generation = True
            answer_mode = "cautious_recommendation_with_clarification"
            need_clarification = True
            reasons.append("warn_ratio_too_high")

        elif pass_count < 3:
            allow_guide_generation = True
            answer_mode = "limited_recommendation"
            reasons.append("safe_candidate_count_less_than_3")

        return {
            "stage": "after_critic",
            "ranked_count": ranked_count,
            "pass_count": pass_count,
            "warn_count": warn_count,
            "warn_ratio": round(warn_ratio, 4),
            "need_clarification": need_clarification,
            "allow_guide_generation": allow_guide_generation,
            "answer_mode": answer_mode,
            "decision_reasons": reasons,
        }

    def run(
        self,
        stage: str,
        query: str,
        intent_data: Optional[Dict[str, Any]] = None,
        retrieval_result: Optional[List[Dict[str, Any]]] = None,
        ranking_result: Optional[List[Dict[str, Any]]] = None,
        critique_result: Optional[Dict[str, Any]] = None,
        previous_plan: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        intent_data = intent_data or {}

        if stage == "after_intent":
            return self.plan_after_intent(
                query=query,
                intent_data=intent_data,
            )

        if stage == "after_retrieval":
            return self.plan_after_retrieval(
                query=query,
                intent_data=intent_data,
                retrieval_result=retrieval_result or [],
                previous_plan=previous_plan,
            )

        if stage == "after_critic":
            return self.plan_after_critic(
                query=query,
                intent_data=intent_data,
                ranking_result=ranking_result or [],
                critique_result=critique_result or {},
            )

        raise ValueError(
            f"Unsupported planner stage: {stage}. "
            "Supported stages: after_intent, after_retrieval, after_critic."
        )

    def to_artifact(
        self,
        task_id: str,
        data: Dict[str, Any],
    ) -> Artifact:
        return Artifact(
            name="planner_decision.json",
            task_id=task_id,
            data=data,
            created_by=self.name,
        )


def _run_self_test() -> int:
    print("====== PlannerAgent Self Test ======")

    planner = PlannerAgent()

    intent_data = {
        "intent": "product_search",
        "category": "phone case",
        "product_type": "case",
        "target_product": "iphone 12 phone case",
        "required_terms": ["iphone 12", "phone case"],
        "model_constraints": {"model": "iPhone 12"},
        "attribute_constraints": {},
        "query_rewrites": [
            "iphone 12 case",
            "case for iphone 12",
        ],
        "need_clarification": False,
    }

    after_intent = planner.run(
        stage="after_intent",
        query="iphone 12 phone case",
        intent_data=intent_data,
    )

    print("[after_intent]")
    print(after_intent)

    assert after_intent["should_continue"] is True
    assert after_intent["retrieval_top_k"] == 30
    assert after_intent["use_llm_judge"] is True
    assert after_intent["llm_judge_max_candidates"] == 8

    after_retrieval = planner.run(
        stage="after_retrieval",
        query="iphone 12 phone case",
        intent_data=intent_data,
        retrieval_result=[{"product_id": "A"}],
        previous_plan=after_intent,
    )

    print("[after_retrieval]")
    print(after_retrieval)

    assert after_retrieval["should_retry_retrieval"] is True
    assert after_retrieval["retry_top_k"] >= 30

    after_critic = planner.run(
        stage="after_critic",
        query="iphone 12 phone case",
        intent_data=intent_data,
        ranking_result=[{"product_id": "A"}, {"product_id": "B"}, {"product_id": "C"}],
        critique_result={
            "pass_count": 1,
            "warn_count": 2,
            "need_clarification": False,
        },
    )

    print("[after_critic]")
    print(after_critic)

    assert after_critic["answer_mode"] == "cautious_recommendation_with_clarification"
    assert after_critic["need_clarification"] is True

    print("[Result] status=success")
    print("====== PlannerAgent Self Test Finished ======")

    return 0


if __name__ == "__main__":
    raise SystemExit(_run_self_test())