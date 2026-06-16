from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from tools.llm_provider import get_llm_provider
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


def _ensure_dict(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return value
    return {}


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """
    从 LLM 返回文本中提取 JSON 对象。

    兼容情况：
    1. 直接返回 JSON
    2. 返回 ```json ... ```
    3. JSON 前后带少量解释文本

    解析失败返回 None，由上层走规则兜底。
    """
    if not text:
        return None

    cleaned = text.strip()

    fenced_match = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )

    if fenced_match:
        cleaned = fenced_match.group(1).strip()

    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start >= 0 and end > start:
            cleaned = cleaned[start : end + 1]

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None

    if not isinstance(parsed, dict):
        return None

    return parsed


def _build_prompt(query: str) -> str:
    """
    构造严格的 LLM 意图解析提示词。

    核心原则：
    1. 只能抽取用户明确表达的约束。
    2. 不能根据常识脑补商品属性。
    3. 必须输出 JSON。
    4. 不要输出解释文字。
    """
    return f"""
你是一个电商搜索系统中的意图解析模块。你的任务是把用户搜索 query 解析成结构化 JSON。

重要规则：
1. 只能抽取用户明确说出的信息。
2. 不要根据常识脑补用户没有说的约束。
3. 不要编造品牌、价格、颜色、型号、材质、功能。
4. 如果用户没有说价格，就不要输出价格约束。
5. 如果用户没有说品牌，就不要输出品牌约束。
6. 如果用户没有说颜色，就不要输出颜色约束。
7. 如果 query 信息不足但仍能搜索，need_clarification=false。
8. 只有当缺少关键信息导致无法搜索时，need_clarification=true。
9. 必须只输出 JSON，不要输出任何解释文字。
10. JSON 字段必须完整，即使为空也要保留。

请按以下 JSON 格式输出：

{{
  "intent": "product_search",
  "category": "string",
  "product_type": "string",
  "target_product": "string",
  "required_terms": [],
  "forbidden_terms": [],
  "brand_constraints": [],
  "model_constraints": {{}},
  "attribute_constraints": {{}},
  "price_constraints": {{}},
  "soft_preferences": [],
  "use_case": null,
  "query_rewrites": [],
  "need_clarification": false,
  "clarification_question": null
}}

字段解释：
- intent：如果是购物搜索，填 product_search；否则填 other。
- category：商品大类，例如 bluetooth speaker、phone case、running shoes。
- product_type：核心商品类型，例如 speaker、case、shoes、mouse、backpack。
- target_product：保留用户核心搜索目标。
- required_terms：商品必须匹配的核心词。
- forbidden_terms：明显不应该出现的词。不要随便编造。
- brand_constraints：用户明确指定的品牌。
- model_constraints：用户明确指定的型号，例如 iPhone 12。
- attribute_constraints：用户明确提出的属性，例如 waterproof、wireless、bluetooth、electric、non_slip、thick。
- price_constraints：只有用户明确说价格时才填写。
- soft_preferences：弱偏好，例如 school、kids、laptop、gift。
- use_case：使用场景，例如 shower、school、running；没有则为 null。
- query_rewrites：生成 2 到 4 个适合电商搜索的英文改写 query。
- need_clarification：是否需要追问。
- clarification_question：需要追问时的问题，否则为 null。

用户 query：
{query}
""".strip()


def _build_rule_fallback_result(query: str, reason: str) -> Dict[str, Any]:
    """
    LLM 不可用或 JSON 解析失败时，使用规则解析兜底。
    """
    rule_constraints = parse_query_constraints(query)

    core_terms = rule_constraints.get("core_product_terms", [])
    required_terms = rule_constraints.get("required_terms", [])
    soft_terms = rule_constraints.get("soft_terms", [])

    if core_terms:
        product_type = " ".join(core_terms)
    elif required_terms:
        product_type = required_terms[0]
    else:
        product_type = "unknown"

    if product_type == "unknown":
        category = "unknown"
    else:
        category = product_type

    query_rewrites = [
        query,
        " ".join(required_terms + soft_terms).strip(),
        f"best {query}",
    ]

    query_rewrites = [item for item in _ensure_list(query_rewrites) if item]

    return {
        "intent": "product_search",
        "category": category,
        "product_type": product_type,
        "target_product": query,
        "required_terms": _ensure_list(required_terms),
        "forbidden_terms": _ensure_list(rule_constraints.get("forbidden_terms", [])),
        "brand_constraints": [],
        "model_constraints": _ensure_dict(rule_constraints.get("model_constraints", {})),
        "attribute_constraints": _ensure_dict(rule_constraints.get("attribute_constraints", {})),
        "price_constraints": {},
        "soft_preferences": _ensure_list(soft_terms),
        "use_case": None,
        "query_rewrites": query_rewrites,
        "need_clarification": False,
        "clarification_question": None,
        "constraints": rule_constraints,
        "parser": {
            "mode": "rule_fallback",
            "reason": reason,
        },
    }


def _validate_and_merge_result(
    query: str,
    llm_result: Dict[str, Any],
    raw_response: str,
) -> Dict[str, Any]:
    """
    校验 LLM JSON，并合并规则解析结果。

    设计原则：
    1. LLM 负责语义理解。
    2. 规则工具负责补充硬约束。
    3. 返回结构兼容现有 IntentAgent。
    """
    rule_constraints = parse_query_constraints(query)

    intent = _safe_str(llm_result.get("intent")) or "product_search"
    if intent not in {"product_search", "other"}:
        intent = "product_search"

    category = _safe_str(llm_result.get("category")) or "unknown"
    product_type = _safe_str(llm_result.get("product_type")) or "unknown"
    target_product = _safe_str(llm_result.get("target_product")) or query

    llm_required_terms = _ensure_list(llm_result.get("required_terms"))
    llm_forbidden_terms = _ensure_list(llm_result.get("forbidden_terms"))
    llm_soft_preferences = _ensure_list(llm_result.get("soft_preferences"))

    rule_required_terms = _ensure_list(rule_constraints.get("required_terms", []))
    rule_forbidden_terms = _ensure_list(rule_constraints.get("forbidden_terms", []))
    rule_soft_terms = _ensure_list(rule_constraints.get("soft_terms", []))

    required_terms = _ensure_list(llm_required_terms + rule_required_terms)
    forbidden_terms = _ensure_list(llm_forbidden_terms + rule_forbidden_terms)
    soft_preferences = _ensure_list(llm_soft_preferences + rule_soft_terms)

    model_constraints = _ensure_dict(llm_result.get("model_constraints"))
    rule_model_constraints = _ensure_dict(rule_constraints.get("model_constraints"))

    for key, value in rule_model_constraints.items():
        if key not in model_constraints:
            model_constraints[key] = value

    attribute_constraints = _ensure_dict(llm_result.get("attribute_constraints"))
    rule_attribute_constraints = _ensure_dict(rule_constraints.get("attribute_constraints"))

    for key, value in rule_attribute_constraints.items():
        if key not in attribute_constraints:
            attribute_constraints[key] = value

    query_rewrites = _ensure_list(llm_result.get("query_rewrites"))
    if not query_rewrites:
        query_rewrites = [query]

    if query not in query_rewrites:
        query_rewrites.insert(0, query)

    need_clarification = bool(llm_result.get("need_clarification", False))
    clarification_question = llm_result.get("clarification_question")

    if not need_clarification:
        clarification_question = None

    constraints = {
        "query": query,
        "core_product_terms": _ensure_list(rule_constraints.get("core_product_terms", [])),
        "required_terms": required_terms,
        "forbidden_terms": forbidden_terms,
        "model_constraints": model_constraints,
        "attribute_constraints": attribute_constraints,
        "price_constraints": _ensure_dict(llm_result.get("price_constraints")),
        "soft_terms": soft_preferences,
        "notes": _ensure_list(rule_constraints.get("notes", []))
        + ["merged_with_llm_intent_parser"],
    }

    return {
        "intent": intent,
        "category": category,
        "product_type": product_type,
        "target_product": target_product,
        "required_terms": required_terms,
        "forbidden_terms": forbidden_terms,
        "brand_constraints": _ensure_list(llm_result.get("brand_constraints")),
        "model_constraints": model_constraints,
        "attribute_constraints": attribute_constraints,
        "price_constraints": _ensure_dict(llm_result.get("price_constraints")),
        "soft_preferences": soft_preferences,
        "use_case": llm_result.get("use_case"),
        "query_rewrites": query_rewrites,
        "need_clarification": need_clarification,
        "clarification_question": clarification_question,
        "constraints": constraints,
        "parser": {
            "mode": "llm_with_rule_merge",
            "llm_provider_used": True,
            "raw_response_preview": raw_response[:500],
        },
    }


class LLMIntentParser:
    """
    LLM 意图解析器。

    当前定位：
    1. 独立工具，不直接改主链路。
    2. 调用 LLM 输出结构化 JSON。
    3. 使用规则约束解析做校验和兜底。
    4. 返回结果兼容现有 IntentAgent。
    """

    def __init__(self):
        self.llm = get_llm_provider()

    def parse(self, query: str) -> Dict[str, Any]:
        query = _safe_str(query)

        if not query:
            return _build_rule_fallback_result(
                query=query,
                reason="empty_query",
            )

        prompt = _build_prompt(query)

        try:
            raw_response = self.llm.generate(prompt)
        except Exception as exc:
            return _build_rule_fallback_result(
                query=query,
                reason=f"llm_failed: {repr(exc)}",
            )

        parsed = _extract_json_object(raw_response)

        if parsed is None:
            return _build_rule_fallback_result(
                query=query,
                reason="llm_returned_non_json",
            )

        return _validate_and_merge_result(
            query=query,
            llm_result=parsed,
            raw_response=raw_response,
        )


def parse_intent_with_llm(query: str) -> Dict[str, Any]:
    parser = LLMIntentParser()
    return parser.parse(query)


def _run_self_test() -> int:
    queries = [
        "waterproof bluetooth shower speaker",
        "iphone 12 phone case",
        "wireless mouse laptop",
        "coffee grinder electric",
        "kids backpack school",
    ]

    parser = LLMIntentParser()

    print("====== LLM Intent Parser Self Test ======")
    print(f"provider = {parser.llm.provider_name}")
    print(f"model    = {parser.llm.model}")

    for query in queries:
        print("-" * 100)
        print(f"QUERY: {query}")

        result = parser.parse(query)

        print(json.dumps(result, ensure_ascii=False, indent=2))

        if not result.get("intent"):
            print("[FAIL] intent is empty")
            return 1

        if not isinstance(result.get("query_rewrites"), list):
            print("[FAIL] query_rewrites is not list")
            return 1

        if not isinstance(result.get("constraints"), dict):
            print("[FAIL] constraints is not dict")
            return 1

    print("-" * 100)
    print("[Result] status=success")
    print("====== LLM Intent Parser Self Test Passed ======")

    return 0


if __name__ == "__main__":
    raise SystemExit(_run_self_test())