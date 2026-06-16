from __future__ import annotations

from typing import Any, Dict, List

from a2a_core.artifact import Artifact
from tools.llm_intent_parser import LLMIntentParser
from tools.query_constraint_tool import parse_query_constraints


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _ensure_list(value: Any) -> List[str]:
    if not isinstance(value, list):
        return []

    result = []
    seen = set()

    for item in value:
        text = _safe_str(item)
        if not text:
            continue

        key = text.lower()
        if key in seen:
            continue

        seen.add(key)
        result.append(text)

    return result


def _build_rule_only_intent(query: str, reason: str) -> Dict[str, Any]:
    """
    当 LLMIntentParser 初始化失败时，使用规则解析兜底。

    这层兜底和 tools.llm_intent_parser 内部兜底不同：
    - tools.llm_intent_parser 内部兜底：LLM 调用失败、LLM 非 JSON 时触发。
    - 这里的兜底：LLM provider 初始化失败时触发，例如 .env 缺 key。
    """
    rule_constraints = parse_query_constraints(query)

    core_terms = _ensure_list(rule_constraints.get("core_product_terms", []))
    required_terms = _ensure_list(rule_constraints.get("required_terms", []))
    soft_terms = _ensure_list(rule_constraints.get("soft_terms", []))

    if core_terms:
        product_type = " ".join(core_terms)
    elif required_terms:
        product_type = required_terms[0]
    else:
        product_type = "unknown"

    category = product_type if product_type != "unknown" else "unknown"

    query_rewrites = _ensure_list(
        [
            query,
            " ".join(required_terms + soft_terms).strip(),
            f"best {query}",
        ]
    )

    return {
        "intent": "product_search",
        "category": category,
        "product_type": product_type,
        "target_product": query,
        "required_terms": required_terms,
        "forbidden_terms": _ensure_list(rule_constraints.get("forbidden_terms", [])),
        "brand_constraints": [],
        "model_constraints": rule_constraints.get("model_constraints", {}) or {},
        "attribute_constraints": rule_constraints.get("attribute_constraints", {}) or {},
        "price_constraints": {},
        "soft_preferences": soft_terms,
        "use_case": None,
        "query_rewrites": query_rewrites,
        "need_clarification": False,
        "clarification_question": None,
        "constraints": rule_constraints,
        "parser": {
            "mode": "rule_only_intent_agent_fallback",
            "reason": reason,
        },
    }


class IntentAgent:
    """
    意图解析 Agent。

    当前职责：
    1. 调用 LLM 做结构化意图解析。
    2. 合并规则约束解析结果，补充硬约束。
    3. 输出兼容主链路的 intent_result。
    4. 当 LLM 不可用时，自动回退到规则解析，保证主链路可跑通。

    注意：
    - LLM 只负责解析用户 query，不直接决定最终推荐商品。
    - 规则约束仍然保留，用于过滤和防止明显错配。
    - 当前不是完全自治 Agent，而是强编排系统中的意图解析模块。
    """

    def __init__(self):
        self.name = "intent_agent"

        self.intent_parser = None
        self.parser_init_error = None

        try:
            self.intent_parser = LLMIntentParser()
        except Exception as exc:
            self.parser_init_error = repr(exc)

    def run(self, user_input: Dict[str, Any]) -> Dict[str, Any]:
        query = _safe_str(user_input.get("query", ""))

        if self.intent_parser is None:
            return _build_rule_only_intent(
                query=query,
                reason=f"llm_intent_parser_init_failed: {self.parser_init_error}",
            )

        result = self.intent_parser.parse(query)

        # 保证旧主链路依赖字段一定存在。
        result.setdefault("intent", "product_search")
        result.setdefault("category", "unknown")
        result.setdefault("constraints", {})
        result.setdefault("query_rewrites", [query])
        result.setdefault("need_clarification", False)

        if not isinstance(result.get("query_rewrites"), list):
            result["query_rewrites"] = [query]

        if not isinstance(result.get("constraints"), dict):
            result["constraints"] = {}

        return result

    def to_artifact(self, task_id: str, data: Dict[str, Any]) -> Artifact:
        return Artifact(
            name="intent_parse.json",
            task_id=task_id,
            data=data,
            created_by=self.name,
        )