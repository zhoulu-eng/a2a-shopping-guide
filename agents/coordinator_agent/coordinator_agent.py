from __future__ import annotations

import uuid
from typing import Any, Dict, List

from a2a_core.task import Task
from memory.artifact_store import ArtifactStore
from a2a_core.registry import AgentRegistry

from agents.intent_agent.intent_agent import IntentAgent
from agents.planner_agent.planner_agent import PlannerAgent
from agents.retrieval_agent.retrieval_agent import RetrievalAgent
from agents.ranking_agent.ranking_agent import RankingAgent
from agents.critic_agent.critic_agent import CriticAgent
from agents.guide_agent.guide_agent import GuideAgent


class CoordinatorAgent:
    """
    Registry-driven Coordinator

    当前职责：
    1. 串联 Intent → Planner → Retrieval → Planner → Ranking → Critic → Planner → Guide
    2. 使用 PlannerAgent 做条件分支决策
    3. 保存各阶段 artifact
    4. 保存轻量级 task_trace

    当前升级点：
    - 不再是完全固定 pipeline
    - Planner after_intent 决定 retrieval_top_k / 是否启用 LLM Judge
    - Planner after_retrieval 判断候选不足时是否扩大候选池重试
    - Planner after_critic 判断最终回答模式：正常推荐 / 谨慎推荐 / 无安全候选
    """

    def __init__(self):
        self.artifact_store = ArtifactStore()
        self.registry = AgentRegistry()

        self.registry.register(
            type("Card", (), {"name": "intent_agent"})()
        )
        self.registry.register(
            type("Card", (), {"name": "planner_agent"})()
        )
        self.registry.register(
            type("Card", (), {"name": "retrieval_agent"})()
        )
        self.registry.register(
            type("Card", (), {"name": "ranking_agent"})()
        )
        self.registry.register(
            type("Card", (), {"name": "critic_agent"})()
        )
        self.registry.register(
            type("Card", (), {"name": "guide_agent"})()
        )

        self.intent_agent = IntentAgent()
        self.planner_agent = PlannerAgent()
        self.retrieval_agent = RetrievalAgent()
        self.ranking_agent = RankingAgent()
        self.critic_agent = CriticAgent()
        self.guide_agent = GuideAgent()

    def _summarize_intent_trace(self, intent_result: Dict[str, Any]) -> Dict[str, Any]:
        query_rewrites = intent_result.get("query_rewrites", [])
        if not isinstance(query_rewrites, list):
            query_rewrites = []

        parser_info = intent_result.get("parser_info", {}) or {}
        if not isinstance(parser_info, dict):
            parser_info = {}

        return {
            "intent": intent_result.get("intent"),
            "category": intent_result.get("category"),
            "product_type": intent_result.get("product_type"),
            "target_product": intent_result.get("target_product"),
            "constraints": intent_result.get("constraints", {}),
            "required_term_count": len(intent_result.get("required_terms", []) or []),
            "forbidden_term_count": len(intent_result.get("forbidden_terms", []) or []),
            "query_rewrite_count": len(query_rewrites),
            "need_clarification": intent_result.get("need_clarification", False),
            "parser_mode": parser_info.get("mode"),
            "llm_provider_used": parser_info.get("llm_provider_used"),
        }

    def _summarize_planner_trace(self, planner_result: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "stage": planner_result.get("stage"),
            "planner_mode": planner_result.get("planner_mode"),
            "should_continue": planner_result.get("should_continue"),
            "retrieval_top_k": planner_result.get("retrieval_top_k"),
            "use_llm_judge": planner_result.get("use_llm_judge"),
            "llm_judge_max_candidates": planner_result.get("llm_judge_max_candidates"),
            "should_retry_retrieval": planner_result.get("should_retry_retrieval"),
            "retry_top_k": planner_result.get("retry_top_k"),
            "candidate_count": planner_result.get("candidate_count"),
            "answer_mode": planner_result.get("answer_mode"),
            "warn_ratio": planner_result.get("warn_ratio"),
            "need_clarification": planner_result.get("need_clarification"),
            "decision_reasons": planner_result.get("decision_reasons", []),
        }

    def _summarize_critic_trace(self, critique_result: Dict[str, Any]) -> Dict[str, Any]:
        reviews = critique_result.get("reviews", [])
        if not isinstance(reviews, list):
            reviews = []

        blocked_product_ids = []
        for review in reviews:
            if not isinstance(review, dict):
                continue
            if review.get("status") == "warn":
                product_id = review.get("product_id")
                if product_id:
                    blocked_product_ids.append(product_id)

        llm_judge_summary = critique_result.get("llm_judge_summary", {}) or {}
        if not isinstance(llm_judge_summary, dict):
            llm_judge_summary = {}

        return {
            "critic_mode": critique_result.get("critic_mode"),
            "overall_status": critique_result.get("overall_status"),
            "pass_count": critique_result.get("pass_count", 0),
            "warn_count": critique_result.get("warn_count", 0),
            "need_clarification": critique_result.get("need_clarification", False),
            "clarification_question_count": len(
                critique_result.get("clarification_questions", []) or []
            ),
            "blocked_product_ids": blocked_product_ids,
            "llm_judge": {
                "judge_mode": llm_judge_summary.get("judge_mode"),
                "llm_used": llm_judge_summary.get("llm_used", False),
                "llm_error": llm_judge_summary.get("llm_error"),
                "pass_count": llm_judge_summary.get("pass_count", 0),
                "warn_count": llm_judge_summary.get("warn_count", 0),
            },
        }

    def _summarize_guide_trace(self, guide_result: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "recommended_count": guide_result.get("recommended_count", 0),
            "risky_count": guide_result.get("risky_count", 0),
            "critic_status": guide_result.get("critic_status"),
            "generation_mode": guide_result.get("generation_mode"),
            "llm_used": guide_result.get("llm_used"),
            "llm_error": guide_result.get("llm_error"),
            "no_recommendation_reason": guide_result.get("no_recommendation_reason"),
        }

    def _save_guide_llm_artifacts(
        self,
        task_id: str,
        guide_result: Dict[str, Any],
    ) -> None:
        """
        如果 GuideAgent 返回了 LLM 调试信息，就额外落盘。
        没有这些字段也不报错，保证兼容模板版 GuideAgent。
        """
        generation_summary = {
            "generation_mode": guide_result.get("generation_mode"),
            "llm_used": guide_result.get("llm_used"),
            "llm_error": guide_result.get("llm_error"),
            "recommended_count": guide_result.get("recommended_count", 0),
            "risky_count": guide_result.get("risky_count", 0),
            "critic_status": guide_result.get("critic_status"),
            "no_recommendation_reason": guide_result.get("no_recommendation_reason"),
        }

        self.artifact_store.save_json(
            task_id,
            "guide_generation_summary",
            generation_summary,
        )

        if guide_result.get("llm_context") is not None:
            self.artifact_store.save_json(
                task_id,
                "guide_llm_context",
                guide_result.get("llm_context"),
            )

        if guide_result.get("llm_structured_response") is not None:
            self.artifact_store.save_json(
                task_id,
                "guide_llm_structured_response",
                guide_result.get("llm_structured_response"),
            )

        if guide_result.get("llm_prompt") is not None:
            self.artifact_store.save_text(
                task_id,
                "guide_llm_prompt",
                str(guide_result.get("llm_prompt")),
            )

        if guide_result.get("llm_raw_response") is not None:
            self.artifact_store.save_text(
                task_id,
                "guide_llm_raw_response",
                str(guide_result.get("llm_raw_response")),
            )

    def _build_clarification_answer(
        self,
        query: str,
        intent_result: Dict[str, Any],
        planner_result: Dict[str, Any],
    ) -> str:
        questions = intent_result.get("clarification_questions", []) or []
        if not isinstance(questions, list):
            questions = []

        if not questions:
            questions = [
                "请补充你更关注的品牌、预算、尺寸、颜色、型号或具体使用场景。"
            ]

        question_lines = "\n".join(
            f"- {question}"
            for question in questions
            if str(question).strip()
        )

        return f"""# 智购搜导需要进一步确认需求

你的搜索是：**{query}**

当前 IntentAgent / PlannerAgent 判断需求还不够明确，因此暂时不直接推荐商品。

## 建议补充信息

{question_lines}

## Planner 决策原因

{planner_result.get("decision_reasons", [])}
"""

    def _run_guide(
        self,
        query: str,
        ranked_items: List[Dict[str, Any]],
        critique_result: Dict[str, Any],
        intent_result: Dict[str, Any],
        planner_after_critic: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        兼容两种 GuideAgent：
        1. 新版支持 intent_data
        2. 旧版只支持 query / ranking_result / critique
        """
        critique_with_planner = dict(critique_result)
        critique_with_planner["planner_after_critic"] = planner_after_critic

        try:
            return self.guide_agent.run(
                query=query,
                ranking_result=ranked_items,
                critique=critique_with_planner,
                intent_data=intent_result,
            )
        except TypeError:
            return self.guide_agent.run(
                query=query,
                ranking_result=ranked_items,
                critique=critique_with_planner,
            )

    def run(self, query: str) -> dict:
        task_id = str(uuid.uuid4())

        task = Task(
            task_id=task_id,
            input={"query": query},
        )

        task.mark_running()

        # =====================
        # Intent
        # =====================
        intent_result = self.intent_agent.run({"query": query})

        task.add_step(
            "intent_agent",
            "done",
            self._summarize_intent_trace(intent_result),
        )

        self.artifact_store.save_json(task_id, "intent_parse", intent_result)

        # =====================
        # Planner after Intent
        # =====================
        planner_after_intent = self.planner_agent.run(
            stage="after_intent",
            query=query,
            intent_data=intent_result,
        )

        task.add_step(
            "planner_agent",
            "done",
            self._summarize_planner_trace(planner_after_intent),
        )

        self.artifact_store.save_json(
            task_id,
            "planner_after_intent",
            planner_after_intent,
        )

        if not planner_after_intent.get("should_continue", True):
            final_answer = self._build_clarification_answer(
                query=query,
                intent_result=intent_result,
                planner_result=planner_after_intent,
            )

            self.artifact_store.save_text(
                task_id,
                "final_answer",
                final_answer,
            )

            task.add_step(
                "guide_agent",
                "done",
                {
                    "answer_mode": "clarification_only",
                    "recommended_count": 0,
                    "risky_count": 0,
                },
            )

            task.mark_completed()
            self.artifact_store.save_json(task_id, "task_trace", task.model_dump())

            return {
                "task_id": task_id,
                "final_answer": final_answer,
                "trace": task.steps,
                "artifacts_path": self.artifact_store._task_dir(task_id),
            }

        # =====================
        # Retrieval
        # =====================
        retrieval_top_k = int(planner_after_intent.get("retrieval_top_k", 15) or 15)

        retrieval_result = self.retrieval_agent.run(
            query=query,
            intent_data=intent_result,
            top_k=retrieval_top_k,
        )

        task.add_step(
            "retrieval_agent",
            "done",
            {
                "candidate_count": len(retrieval_result),
                "top_k": retrieval_top_k,
                "controlled_by_planner": True,
            },
        )

        self.artifact_store.save_json(
            task_id,
            "retrieval_result",
            {
                "top_k": retrieval_top_k,
                "results": retrieval_result,
            },
        )

        # =====================
        # Planner after Retrieval
        # =====================
        planner_after_retrieval = self.planner_agent.run(
            stage="after_retrieval",
            query=query,
            intent_data=intent_result,
            retrieval_result=retrieval_result,
            previous_plan=planner_after_intent,
        )

        task.add_step(
            "planner_agent",
            "done",
            self._summarize_planner_trace(planner_after_retrieval),
        )

        self.artifact_store.save_json(
            task_id,
            "planner_after_retrieval",
            planner_after_retrieval,
        )

        # 如果候选过少，Planner 触发扩大候选池重试。
        if planner_after_retrieval.get("should_retry_retrieval"):
            retry_top_k = int(
                planner_after_retrieval.get("retry_top_k", retrieval_top_k * 2)
                or retrieval_top_k * 2
            )

            retry_result = self.retrieval_agent.run(
                query=query,
                intent_data=intent_result,
                top_k=retry_top_k,
            )

            self.artifact_store.save_json(
                task_id,
                "retrieval_retry_result",
                {
                    "top_k": retry_top_k,
                    "results": retry_result,
                },
            )

            task.add_step(
                "retrieval_agent",
                "done",
                {
                    "retry": True,
                    "candidate_count": len(retry_result),
                    "top_k": retry_top_k,
                    "reason": "planner_after_retrieval_requested_retry",
                },
            )

            retrieval_result = retry_result
            retrieval_top_k = retry_top_k

        # =====================
        # Ranking
        # =====================
        ranking_result = self.ranking_agent.run(
            query=query,
            retrieval_results=retrieval_result,
        )

        ranked_items = ranking_result.get("ranking_result", [])
        if not isinstance(ranked_items, list):
            ranked_items = []

        task.add_step(
            "ranking_agent",
            "done",
            {
                "ranked_count": len(ranked_items),
                "retrieval_top_k": retrieval_top_k,
            },
        )

        self.artifact_store.save_json(
            task_id,
            "ranking_result",
            ranking_result,
        )

        # =====================
        # Critic
        # =====================
        critique_result = self.critic_agent.run(
            query=query,
            ranking_result=ranked_items,
            intent_data=intent_result,
            use_llm_judge=bool(planner_after_intent.get("use_llm_judge", True)),
            llm_judge_max_candidates=int(
                planner_after_intent.get("llm_judge_max_candidates", 5) or 5
            ),
        )

        task.add_step(
            "critic_agent",
            "done",
            self._summarize_critic_trace(critique_result),
        )

        self.artifact_store.save_json(task_id, "critique", critique_result)

        # =====================
        # Planner after Critic
        # =====================
        planner_after_critic = self.planner_agent.run(
            stage="after_critic",
            query=query,
            intent_data=intent_result,
            ranking_result=ranked_items,
            critique_result=critique_result,
        )

        task.add_step(
            "planner_agent",
            "done",
            self._summarize_planner_trace(planner_after_critic),
        )

        self.artifact_store.save_json(
            task_id,
            "planner_after_critic",
            planner_after_critic,
        )

        # =====================
        # Guide
        # =====================
        guide_result = self._run_guide(
            query=query,
            ranked_items=ranked_items,
            critique_result=critique_result,
            intent_result=intent_result,
            planner_after_critic=planner_after_critic,
        )

        task.add_step(
            "guide_agent",
            "done",
            self._summarize_guide_trace(guide_result),
        )

        final_answer = guide_result.get("final_answer", "")

        self.artifact_store.save_text(
            task_id,
            "final_answer",
            final_answer,
        )

        self._save_guide_llm_artifacts(
            task_id=task_id,
            guide_result=guide_result,
        )

        task.mark_completed()

        self.artifact_store.save_json(task_id, "task_trace", task.model_dump())

        return {
            "task_id": task_id,
            "final_answer": final_answer,
            "trace": task.steps,
            "artifacts_path": self.artifact_store._task_dir(task_id),
        }