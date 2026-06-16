from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from tools.llm_provider import get_llm_provider


SearchResult = Dict[str, Any]


ALLOWED_STATUS = {"pass", "warn"}
ALLOWED_RISK_TYPES = {
    "pass",
    "category_mismatch",
    "attribute_mismatch",
    "model_mismatch",
    "accessory_mismatch",
    "insufficient_evidence",
    "query_intent_mismatch",
    "other",
}


class LLMJudgeTool:
    """
    LLM-as-Judge 候选商品相关性审查工具。

    设计目标：
    1. 不再为每个 query 写大量硬规则
    2. 用 LLM 判断 query 与 candidate 是否匹配
    3. 输出结构化审查结果，供 CriticAgent 使用
    4. LLM 不可用或输出不合法时，不阻塞主链路

    重要原则：
    - LLM Judge 只做审查，不做推荐生成
    - 只允许基于商品字段判断
    - 不允许根据品牌常识、销量、价格、评论等外部知识判断
    - 输出必须是 JSON
    """

    def __init__(self):
        self.llm = None
        self.llm_init_error: Optional[str] = None

        try:
            self.llm = get_llm_provider()
        except Exception as exc:
            self.llm_init_error = repr(exc)

    def _safe_text(self, value: Any, max_len: int = 320) -> str:
        if value is None:
            return ""

        text = str(value).replace("\r\n", " ").replace("\n", " ").strip()
        text = re.sub(r"\s+", " ", text)

        if len(text) > max_len:
            return text[:max_len] + "..."

        return text

    def _get_payload(self, item: SearchResult) -> Dict[str, Any]:
        payload = item.get("payload") or {}
        if isinstance(payload, dict):
            return payload
        return {}

    def _get_item_value(
        self,
        item: SearchResult,
        key: str,
        default: Any = None,
    ) -> Any:
        """
        兼容两种结构：
        1. ranking_result 展平字段：item["product_title"]
        2. retrieval/qdrant 原始结构：item["payload"]["product_title"]
        """
        if key in item:
            return item.get(key, default)

        payload = self._get_payload(item)
        if key in payload:
            return payload.get(key, default)

        return default

    def _compact_candidate(
        self,
        item: SearchResult,
        rank: int,
    ) -> Dict[str, Any]:
        product_id = self._get_item_value(item, "product_id")
        title = self._safe_text(
            self._get_item_value(item, "product_title") or self._get_item_value(item, "title"),
            max_len=260,
        )
        brand = self._safe_text(
            self._get_item_value(item, "product_brand"),
            max_len=80,
        )
        color = self._safe_text(
            self._get_item_value(item, "product_color"),
            max_len=80,
        )
        bullet = self._safe_text(
            self._get_item_value(item, "product_bullet_point"),
            max_len=360,
        )
        description = self._safe_text(
            self._get_item_value(item, "product_description"),
            max_len=360,
        )

        return {
            "rank": rank,
            "product_id": str(product_id) if product_id is not None else "",
            "title": title,
            "brand": brand,
            "color": color,
            "bullet_point": bullet,
            "description": description,
            "score": item.get("final_score", item.get("score")),
            "query_used": item.get("query_used"),
        }

    def _build_prompt(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        intent_data: Optional[Dict[str, Any]],
    ) -> str:
        intent_data = intent_data or {}

        judge_context = {
            "query": query,
            "intent": {
                "category": intent_data.get("category"),
                "product_type": intent_data.get("product_type"),
                "target_product": intent_data.get("target_product"),
                "required_terms": intent_data.get("required_terms", []),
                "forbidden_terms": intent_data.get("forbidden_terms", []),
                "model_constraints": intent_data.get("model_constraints", {}),
                "attribute_constraints": intent_data.get("attribute_constraints", {}),
                "soft_preferences": intent_data.get("soft_preferences", []),
                "use_case": intent_data.get("use_case"),
                "constraints": intent_data.get("constraints", {}),
            },
            "candidates": candidates,
        }

        context_json = json.dumps(judge_context, ensure_ascii=False, indent=2)

        return f"""
你是电商搜索推荐系统中的候选商品相关性审查器，也就是 LLM-as-Judge。

你的任务：
根据用户 query、结构化 intent 和候选商品字段，判断每个 candidate 是否适合进入主推荐。

你只能基于以下字段判断：
- query
- intent
- candidate.title
- candidate.brand
- candidate.color
- candidate.bullet_point
- candidate.description

禁止事项：
1. 不允许根据品牌常识判断。
2. 不允许使用价格、销量、评分、评论等上下文中没有的信息。
3. 不允许编造商品功能。
4. 不允许因为商品“看起来不错”就通过。
5. 不允许把配件当作主商品。
6. 不允许忽略明确型号、性别、尺寸、属性约束。
7. 不允许输出 JSON 以外的解释文字。

审查标准：
- 如果商品类型和 query 目标商品明显不一致，status = "warn"，risk_type = "category_mismatch"。
- 如果用户要主商品，但候选是 case、cover、holder、stand、replacement part 等配件，status = "warn"，risk_type = "accessory_mismatch"。
- 如果 query 有明确型号要求，但候选型号不匹配，status = "warn"，risk_type = "model_mismatch"。
- 如果 query 有明确属性要求，比如 wireless、waterproof、women、kids 等，候选明显冲突，status = "warn"，risk_type = "attribute_mismatch"。
- 如果字段证据不足，但没有明显冲突，status 可以是 "pass"，但 reason 必须保守说明。
- 如果无法判断，优先保守，status = "warn"，risk_type = "insufficient_evidence"。

请输出合法 JSON，格式如下：

{{
  "reviews": [
    {{
      "product_id": "候选商品 product_id",
      "status": "pass 或 warn",
      "risk_type": "pass/category_mismatch/attribute_mismatch/model_mismatch/accessory_mismatch/insufficient_evidence/query_intent_mismatch/other",
      "severity": "none/low/medium/high",
      "confidence": 0.0,
      "reason": "简洁说明，必须基于字段证据",
      "matched_evidence": ["支持通过或风险判断的字段证据"],
      "missing_or_conflicting_evidence": ["缺失或冲突证据"]
    }}
  ],
  "overall_status": "pass 或 warn",
  "need_clarification": false,
  "clarification_questions": []
}}

下面是审查上下文：
{context_json}
""".strip()

    def _looks_like_judge_json(self, value: Any) -> bool:
        if not isinstance(value, dict):
            return False

        reviews = value.get("reviews")
        return isinstance(reviews, list)

    def _extract_json_object(self, text: str) -> Optional[Dict[str, Any]]:
        if not text:
            return None

        cleaned = str(text).strip()

        fenced_match = re.search(
            r"```(?:json)?\s*(.*?)\s*```",
            cleaned,
            flags=re.DOTALL | re.IGNORECASE,
        )

        if fenced_match:
            candidate = fenced_match.group(1).strip()
            try:
                parsed = json.loads(candidate)
                if self._looks_like_judge_json(parsed):
                    return parsed
            except json.JSONDecodeError:
                pass

        try:
            parsed = json.loads(cleaned)
            if self._looks_like_judge_json(parsed):
                return parsed
        except json.JSONDecodeError:
            pass

        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start >= 0 and end > start:
            candidate = cleaned[start : end + 1].strip()
            try:
                parsed = json.loads(candidate)
                if self._looks_like_judge_json(parsed):
                    return parsed
            except json.JSONDecodeError:
                pass

        decoder = json.JSONDecoder()

        for match in re.finditer(r"\{", cleaned):
            candidate = cleaned[match.start() :].strip()
            try:
                parsed, _ = decoder.raw_decode(candidate)
                if self._looks_like_judge_json(parsed):
                    return parsed
            except json.JSONDecodeError:
                continue

        return None

    def _validate_review(
        self,
        review: Dict[str, Any],
        allowed_product_ids: set[str],
    ) -> Optional[Dict[str, Any]]:
        if not isinstance(review, dict):
            return None

        product_id = review.get("product_id")

        if product_id is None:
            return None

        product_id = str(product_id)

        if product_id not in allowed_product_ids:
            return None

        status = str(review.get("status", "warn")).strip().lower()
        if status not in ALLOWED_STATUS:
            status = "warn"

        risk_type = str(review.get("risk_type", "other")).strip().lower()
        if risk_type not in ALLOWED_RISK_TYPES:
            risk_type = "other"

        if status == "pass":
            risk_type = "pass"

        severity = str(review.get("severity", "medium")).strip().lower()
        if severity not in {"none", "low", "medium", "high"}:
            severity = "medium"

        if status == "pass":
            severity = "none"

        try:
            confidence = float(review.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5

        confidence = max(0.0, min(1.0, confidence))

        matched_evidence = review.get("matched_evidence", [])
        if not isinstance(matched_evidence, list):
            matched_evidence = []

        missing_or_conflicting_evidence = review.get("missing_or_conflicting_evidence", [])
        if not isinstance(missing_or_conflicting_evidence, list):
            missing_or_conflicting_evidence = []

        reason = self._safe_text(review.get("reason"), max_len=300)

        if not reason:
            reason = "LLM Judge 未给出明确原因。"

        return {
            "product_id": product_id,
            "status": status,
            "risk_type": risk_type,
            "severity": severity,
            "confidence": confidence,
            "reason": reason,
            "matched_evidence": [
                self._safe_text(x, max_len=180)
                for x in matched_evidence
                if self._safe_text(x, max_len=180)
            ],
            "missing_or_conflicting_evidence": [
                self._safe_text(x, max_len=180)
                for x in missing_or_conflicting_evidence
                if self._safe_text(x, max_len=180)
            ],
        }

    def _validate_output(
        self,
        parsed: Dict[str, Any],
        allowed_product_ids: set[str],
    ) -> Dict[str, Any]:
        raw_reviews = parsed.get("reviews", [])

        if not isinstance(raw_reviews, list):
            raw_reviews = []

        reviews = []

        for review in raw_reviews:
            validated = self._validate_review(
                review=review,
                allowed_product_ids=allowed_product_ids,
            )

            if validated is not None:
                reviews.append(validated)

        warn_count = sum(1 for item in reviews if item.get("status") == "warn")
        pass_count = sum(1 for item in reviews if item.get("status") == "pass")

        overall_status = "warn" if warn_count > 0 else "pass"

        clarification_questions = parsed.get("clarification_questions", [])
        if not isinstance(clarification_questions, list):
            clarification_questions = []

        need_clarification = bool(parsed.get("need_clarification", False))

        return {
            "overall_status": overall_status,
            "pass_count": pass_count,
            "warn_count": warn_count,
            "reviews": reviews,
            "need_clarification": need_clarification,
            "clarification_questions": [
                self._safe_text(q, max_len=180)
                for q in clarification_questions
                if self._safe_text(q, max_len=180)
            ],
        }

    def _empty_result(
        self,
        mode: str,
        error: Optional[str],
        compact_candidates: List[Dict[str, Any]],
        prompt: Optional[str] = None,
        raw_response: Optional[str] = None,
    ) -> Dict[str, Any]:
        return {
            "judge_mode": mode,
            "llm_used": False,
            "llm_error": error,
            "overall_status": "pass",
            "pass_count": 0,
            "warn_count": 0,
            "reviews": [],
            "need_clarification": False,
            "clarification_questions": [],
            "compact_candidates": compact_candidates,
            "llm_prompt": prompt,
            "llm_raw_response": raw_response,
            "llm_structured_response": None,
        }

    def judge_candidates(
        self,
        query: str,
        candidates: List[SearchResult],
        intent_data: Optional[Dict[str, Any]] = None,
        max_candidates: int = 5,
    ) -> Dict[str, Any]:
        """
        批量审查候选商品。

        返回结构：
        {
          "judge_mode": "llm_judge" / "llm_unavailable" / "llm_failed" / "llm_output_invalid",
          "llm_used": bool,
          "overall_status": "pass" / "warn",
          "reviews": [...]
        }
        """
        candidates = candidates or []

        compact_candidates = [
            self._compact_candidate(item=item, rank=rank)
            for rank, item in enumerate(candidates[:max_candidates], start=1)
        ]

        allowed_product_ids = {
            item["product_id"]
            for item in compact_candidates
            if item.get("product_id")
        }

        if not compact_candidates:
            return self._empty_result(
                mode="empty_candidates",
                error=None,
                compact_candidates=[],
            )

        prompt = self._build_prompt(
            query=query,
            candidates=compact_candidates,
            intent_data=intent_data,
        )

        if self.llm is None:
            return self._empty_result(
                mode="llm_unavailable",
                error=f"llm_init_failed: {self.llm_init_error}",
                compact_candidates=compact_candidates,
                prompt=prompt,
            )

        try:
            raw_response = self.llm.generate(prompt)
        except Exception as exc:
            return self._empty_result(
                mode="llm_failed",
                error=f"llm_generate_failed: {repr(exc)}",
                compact_candidates=compact_candidates,
                prompt=prompt,
            )

        parsed = self._extract_json_object(raw_response)

        if parsed is None:
            return self._empty_result(
                mode="llm_output_invalid",
                error="llm_returned_non_json",
                compact_candidates=compact_candidates,
                prompt=prompt,
                raw_response=raw_response,
            )

        validated = self._validate_output(
            parsed=parsed,
            allowed_product_ids=allowed_product_ids,
        )

        return {
            "judge_mode": "llm_judge",
            "llm_used": True,
            "llm_error": None,
            **validated,
            "compact_candidates": compact_candidates,
            "llm_prompt": prompt,
            "llm_raw_response": raw_response,
            "llm_structured_response": parsed,
        }


def _make_candidate(
    product_id: str,
    title: str,
    score: float = 1.0,
    bullet: str = "",
    description: str = "",
) -> SearchResult:
    return {
        "id": product_id,
        "score": score,
        "payload": {
            "product_id": product_id,
            "product_title": title,
            "product_brand": "",
            "product_color": "",
            "product_bullet_point": bullet,
            "product_description": description,
            "product_text": " ".join([title, bullet, description]).strip(),
        },
    }


def _run_self_test() -> int:
    print("====== LLMJudgeTool Self Test ======")

    query = "waterproof bluetooth shower speaker"

    intent_data = {
        "category": "bluetooth speaker",
        "product_type": "speaker",
        "target_product": "bluetooth speaker",
        "required_terms": ["waterproof", "bluetooth", "speaker"],
        "attribute_constraints": {
            "waterproof": True,
            "bluetooth": True,
        },
        "soft_preferences": ["shower"],
    }

    candidates = [
        _make_candidate(
            product_id="good_speaker",
            title="Portable Bluetooth Speaker IP67 Waterproof Mini Speaker for Shower",
        ),
        _make_candidate(
            product_id="bad_case",
            title="Hard Case for COMISO Waterproof Bluetooth Speaker",
        ),
        _make_candidate(
            product_id="bad_earbuds",
            title="Wireless Earbuds Bluetooth 5.0 IPX7 Waterproof",
        ),
    ]

    judge = LLMJudgeTool()

    result = judge.judge_candidates(
        query=query,
        candidates=candidates,
        intent_data=intent_data,
        max_candidates=3,
    )

    print(json.dumps(result, ensure_ascii=False, indent=2))

    if result.get("judge_mode") != "llm_judge":
        print("[WARN] LLM Judge did not run successfully. This is acceptable if provider is mock or API is unavailable.")
    else:
        print("[OK] LLM Judge ran successfully.")

    print("[Result] status=success")
    print("====== LLMJudgeTool Self Test Finished ======")

    return 0


if __name__ == "__main__":
    raise SystemExit(_run_self_test())