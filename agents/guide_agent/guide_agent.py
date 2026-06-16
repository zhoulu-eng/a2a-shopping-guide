from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Set

from a2a_core.artifact import Artifact
from tools.llm_provider import get_llm_provider


class GuideAgent:
    """
    Guide Agent

    当前职责：
    1. 读取 RankingAgent 的排序结果
    2. 读取 CriticAgent 的审查结果
    3. 构造候选商品 evidence pack
    4. 调用 LLM 生成基于证据的中文导购回答
    5. 如果 LLM 不可用或输出不合规，自动回退到模板回答
    6. 输出 final_answer.md，并额外返回 LLM 生成过程信息，方便 artifact 落盘

    重要原则：
    - LLM 只能基于候选商品回答
    - LLM 不允许编造商品、品牌、价格、功能、销量、评价
    - Critic warn 的商品默认不进入主推荐
    - 候选为空或证据不足时，必须保守拒绝推荐
    - ESCI label 不参与在线推荐解释
    """

    def __init__(self):
        self.name = "guide_agent"

        self.llm = None
        self.llm_init_error: Optional[str] = None

        try:
            self.llm = get_llm_provider()
        except Exception as exc:
            self.llm_init_error = repr(exc)

    def _get_warn_product_ids(self, critique: Dict[str, Any]) -> Set[str]:
        warn_ids: Set[str] = set()

        for review in critique.get("reviews", []) or []:
            if not isinstance(review, dict):
                continue

            if review.get("status") == "warn":
                product_id = review.get("product_id")
                if product_id:
                    warn_ids.add(str(product_id))

        return warn_ids

    def _safe_text(self, value: Any, max_len: int = 220) -> str:
        """
        普通字段清洗：用于商品标题、品牌、颜色、bullet、description 等。
        会把换行替换为空格，避免字段证据过长或格式混乱。
        """
        if value is None:
            return ""

        text = str(value).replace("\n", " ").strip()

        if len(text) > max_len:
            return text[:max_len] + "..."

        return text

    def _safe_markdown(self, value: Any, max_len: int = 6000) -> str:
        """
        Markdown 文本清洗：用于 LLM 生成的 final_answer。
        注意：这里必须保留换行，否则 Markdown 会被压成一整段。
        """
        if value is None:
            return ""

        text = str(value).replace("\r\n", "\n").replace("\r", "\n").strip()
        text = re.sub(r"\n{3,}", "\n\n", text)

        if len(text) > max_len:
            return text[:max_len] + "\n\n...内容过长，已截断..."

        return text

    def _as_float(self, value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _get_item_value(self, item: Dict[str, Any], key: str, default: Any = None) -> Any:
        """
        兼容两种数据结构：
        1. RankingAgent 已经展开字段：item["product_title"]
        2. Retrieval 原始结构：item["payload"]["product_title"]
        """
        if key in item:
            return item.get(key, default)

        payload = item.get("payload", {})
        if isinstance(payload, dict) and key in payload:
            return payload.get(key, default)

        return default

    def _evidence_summary(self, item: Dict[str, Any]) -> List[str]:
        evidence = []

        title = self._safe_text(self._get_item_value(item, "product_title"), max_len=160)
        brand = self._safe_text(self._get_item_value(item, "product_brand"), max_len=80)
        color = self._safe_text(self._get_item_value(item, "product_color"), max_len=80)
        bullet = self._safe_text(self._get_item_value(item, "product_bullet_point"), max_len=220)
        description = self._safe_text(self._get_item_value(item, "product_description"), max_len=220)

        if title:
            evidence.append(f"标题：{title}")

        if brand:
            evidence.append(f"品牌：{brand}")

        if color:
            evidence.append(f"颜色：{color}")

        if bullet:
            evidence.append(f"卖点/参数：{bullet}")

        if description:
            evidence.append(f"描述：{description}")

        return evidence

    def _build_reason(self, item: Dict[str, Any]) -> str:
        features = item.get("ranking_features", {}) or {}

        title_overlap = self._as_float(features.get("title_overlap"))
        bullet_overlap = self._as_float(features.get("bullet_overlap"))
        description_overlap = self._as_float(features.get("description_overlap"))
        query_coverage = self._as_float(features.get("query_coverage"))

        reasons = []

        if title_overlap >= 0.5:
            reasons.append("标题与用户需求关键词匹配度较高")

        if bullet_overlap >= 0.25:
            reasons.append("bullet point 中包含部分需求相关信息")

        if description_overlap >= 0.25:
            reasons.append("商品描述中包含部分需求相关信息")

        if query_coverage >= 0.5:
            reasons.append("商品字段整体覆盖了较多查询关键词")

        if not reasons:
            reasons.append("在当前候选集中综合得分较高，但仍建议结合字段证据确认")

        return "；".join(reasons)

    def _compact_item(
        self,
        item: Dict[str, Any],
        status: str,
        critique_notes: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        product_id = self._get_item_value(item, "product_id")
        title = self._safe_text(self._get_item_value(item, "product_title"), max_len=220)
        brand = self._safe_text(self._get_item_value(item, "product_brand"), max_len=100)
        color = self._safe_text(self._get_item_value(item, "product_color"), max_len=80)
        bullet = self._safe_text(self._get_item_value(item, "product_bullet_point"), max_len=260)
        description = self._safe_text(self._get_item_value(item, "product_description"), max_len=260)

        return {
            "product_id": product_id,
            "title": title,
            "brand": brand,
            "color": color,
            "bullet_point": bullet,
            "description": description,
            "final_score": round(self._as_float(item.get("final_score")), 4),
            "vector_score": round(
                self._as_float(item.get("vector_score", item.get("score"))),
                4,
            ),
            "query_used": item.get("query_used"),
            "ranking_reason": self._build_reason(item),
            "critic_status": status,
            "critic_notes": critique_notes or [],
        }

    def _build_critique_map(self, critique: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        result: Dict[str, Dict[str, Any]] = {}

        for review in critique.get("reviews", []) or []:
            if not isinstance(review, dict):
                continue

            product_id = review.get("product_id")
            if not product_id:
                continue

            result[str(product_id)] = review

        return result

    def _build_llm_context(
        self,
        query: str,
        ranking_result: List[Dict[str, Any]],
        critique: Dict[str, Any],
        intent_data: Optional[Dict[str, Any]],
        top_k: int,
    ) -> Dict[str, Any]:
        warn_product_ids = self._get_warn_product_ids(critique)
        critique_map = self._build_critique_map(critique)

        safe_items = [
            item
            for item in ranking_result
            if str(self._get_item_value(item, "product_id")) not in warn_product_ids
        ]

        risky_items = [
            item
            for item in ranking_result
            if str(self._get_item_value(item, "product_id")) in warn_product_ids
        ]

        recommendable_items = [
            self._compact_item(item=item, status="pass")
            for item in safe_items[:top_k]
        ]

        risky_compact_items = []

        for item in risky_items[:3]:
            product_id = self._get_item_value(item, "product_id")
            review = critique_map.get(str(product_id), {})
            reasons = review.get("reasons", []) or review.get("reason", []) or []

            risky_compact_items.append(
                self._compact_item(
                    item=item,
                    status="warn",
                    critique_notes=reasons if isinstance(reasons, list) else [],
                )
            )

        intent_data = intent_data or {}

        context = {
            "query": query,
            "intent": {
                "intent": intent_data.get("intent"),
                "category": intent_data.get("category"),
                "product_type": intent_data.get("product_type"),
                "target_product": intent_data.get("target_product"),
                "required_terms": intent_data.get("required_terms", []),
                "forbidden_terms": intent_data.get("forbidden_terms", []),
                "model_constraints": intent_data.get("model_constraints", {}),
                "attribute_constraints": intent_data.get("attribute_constraints", {}),
                "price_constraints": intent_data.get("price_constraints", {}),
                "soft_preferences": intent_data.get("soft_preferences", []),
                "use_case": intent_data.get("use_case"),
                "query_rewrites": intent_data.get("query_rewrites", []),
                "constraints": intent_data.get("constraints", {}),
            },
            "critic": {
                "overall_status": critique.get("overall_status"),
                "need_clarification": critique.get("need_clarification", False),
                "clarification_questions": critique.get("clarification_questions", []),
            },
            "recommendable_items": recommendable_items,
            "risky_items": risky_compact_items,
            "generation_policy": {
                "only_use_candidate_items": True,
                "do_not_invent_product": True,
                "do_not_invent_price": True,
                "warn_items_not_main_recommendation": True,
                "if_no_recommendable_items_refuse_recommendation": True,
            },
        }

        return context

    def _build_llm_prompt(self, context: Dict[str, Any]) -> str:
        context_json = json.dumps(context, ensure_ascii=False, indent=2)

        return f"""
你是“智购搜导”的导购回答生成模块。你只能基于给定的候选商品字段证据生成回答。

你的任务：
根据 context.recommendable_items 中的候选商品，生成一段中文 Markdown 导购回答。

硬性证据规则：
1. 只能推荐 context.recommendable_items 里的商品。
2. 不允许推荐 context.risky_items 里的商品。
3. 不允许编造商品 ID、商品标题、品牌、价格、销量、评分、评论数量。
4. 不允许使用商品字段中没有出现的信息。
5. 不允许根据常识夸大品牌或商品，例如：
   - 不要说“品牌口碑良好”
   - 不要说“品牌知名度高”
   - 不要说“音质表现值得期待”
   - 不要说“销量高”
   - 不要说“用户评价好”
   - 不要说“性价比高”
   - 不要说“适合长期使用”
   - 不要说“值得购买”
6. 如果某个功能只出现在 title 中，只能说“标题显示”或“从标题看”。
7. 如果某个功能只出现在 bullet_point 或 description 中，只能说“字段显示”。
8. 如果没有看到明确字段证据，不要说该商品具备这个功能。
9. context.risky_items 只能放在“风险提示”里说明，不能作为主推荐。
10. 如果 recommendable_items 为空，必须明确说明当前没有足够可靠的商品，不要强行推荐。
11. 回答要用中文；商品标题、品牌、型号可以保留英文。
12. 输出必须是合法 JSON，不要输出 JSON 以外的解释文字。
13. answer 字段中的换行必须写成 JSON 字符串里的 \\n，不要在字符串内部写未转义换行。
14. recommended_items 里的 product_id 必须来自 context.recommendable_items。

Markdown 格式要求：
answer 字段必须是 Markdown 文本。推荐格式如下：

# 智购搜导推荐结果

## 用户需求理解

用 1 到 2 句话说明用户在找什么，只能基于 query 和 intent。

## 推荐商品

### 1. 商品标题

- 商品 ID：`xxx`
- 推荐依据：从标题/字段看，说明它匹配哪些明确需求。
- 需要注意：如果字段证据不足，要保守说明。

## 风险提示

说明 risky_items 中被拦截的商品，或者说明候选字段证据不足。

## 说明

说明本回答只基于候选商品字段证据生成，没有使用价格、销量、评论等外部信息。

请输出以下 JSON 格式：

{{
  "answer": "Markdown 格式中文导购回答，换行用 \\n 表示",
  "recommended_items": [
    {{
      "product_id": "只能来自 recommendable_items",
      "title": "商品标题",
      "reason": "基于字段证据的推荐理由",
      "matched_constraints": []
    }}
  ],
  "risk_notes": [],
  "no_recommendation_reason": null
}}

如果没有可推荐商品：
- recommended_items 输出空列表
- no_recommendation_reason 写明原因
- answer 中说明建议用户补充需求或扩大商品库。

下面是上下文证据：
{context_json}
""".strip()

    def _looks_like_guide_json(self, value: Any) -> bool:
        """
        只接受 GuideAgent 需要的顶层 JSON。
        防止 JSONDecoder 误抓 context 内部的小对象。
        """
        if not isinstance(value, dict):
            return False

        guide_keys = {
            "answer",
            "recommended_items",
            "risk_notes",
            "no_recommendation_reason",
        }

        return any(key in value for key in guide_keys)

    def _extract_json_object(self, text: str) -> Optional[Dict[str, Any]]:
        """
        从 LLM 返回中提取 GuideAgent 顶层 JSON 对象。

        需要兼容：
        1. 直接返回 JSON
        2. ```json ... ``` 代码块
        3. JSON 前后带解释文字
        4. answer 字段里包含 Markdown 换行、标题、列表

        重要：
        只返回包含 answer / recommended_items / risk_notes / no_recommendation_reason
        这些 GuideAgent 顶层字段的 JSON，避免误抓内部对象。
        """
        if not text:
            return None

        cleaned = str(text).strip()

        # 1. 优先处理 fenced code block
        fenced_match = re.search(
            r"```(?:json)?\s*(.*?)\s*```",
            cleaned,
            flags=re.DOTALL | re.IGNORECASE,
        )

        if fenced_match:
            candidate = fenced_match.group(1).strip()
            try:
                parsed = json.loads(candidate)
                if self._looks_like_guide_json(parsed):
                    return parsed
            except json.JSONDecodeError:
                pass

        # 2. 直接整体解析
        try:
            parsed = json.loads(cleaned)
            if self._looks_like_guide_json(parsed):
                return parsed
        except json.JSONDecodeError:
            pass

        # 3. 从第一个 { 到最后一个 } 截取后解析
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start >= 0 and end > start:
            candidate = cleaned[start : end + 1].strip()
            try:
                parsed = json.loads(candidate)
                if self._looks_like_guide_json(parsed):
                    return parsed
            except json.JSONDecodeError:
                pass

        # 4. 使用 JSONDecoder raw_decode，从每一个 { 位置尝试解析
        decoder = json.JSONDecoder()

        for match in re.finditer(r"\{", cleaned):
            candidate = cleaned[match.start() :].strip()
            try:
                parsed, _ = decoder.raw_decode(candidate)
                if self._looks_like_guide_json(parsed):
                    return parsed
            except json.JSONDecodeError:
                continue

        return None

    def _validate_llm_output(
        self,
        parsed: Dict[str, Any],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        allowed_items = {
            str(item.get("product_id")): item
            for item in context.get("recommendable_items", [])
            if item.get("product_id")
        }

        raw_recommended_items = parsed.get("recommended_items", [])
        if not isinstance(raw_recommended_items, list):
            raw_recommended_items = []

        valid_recommended_items = []

        for item in raw_recommended_items:
            if not isinstance(item, dict):
                continue

            product_id = item.get("product_id")
            if product_id is None:
                continue

            product_id = str(product_id)

            if product_id not in allowed_items:
                continue

            source_item = allowed_items[product_id]

            valid_recommended_items.append(
                {
                    "product_id": product_id,
                    "title": source_item.get("title", ""),
                    "reason": self._safe_text(item.get("reason"), max_len=260),
                    "matched_constraints": item.get("matched_constraints", [])
                    if isinstance(item.get("matched_constraints"), list)
                    else [],
                }
            )

        answer = self._safe_markdown(parsed.get("answer"), max_len=6000)

        if not answer:
            return {
                "valid": False,
                "reason": "empty_answer",
            }

        if context.get("recommendable_items") and not valid_recommended_items:
            return {
                "valid": False,
                "reason": "no_valid_recommended_item_from_llm_output",
            }

        risk_notes = parsed.get("risk_notes", [])
        if not isinstance(risk_notes, list):
            risk_notes = []

        return {
            "valid": True,
            "answer": answer,
            "recommended_items": valid_recommended_items,
            "risk_notes": risk_notes,
            "no_recommendation_reason": parsed.get("no_recommendation_reason"),
        }

    def _build_template_answer(
        self,
        query: str,
        ranking_result: List[Dict[str, Any]],
        critique: Dict[str, Any],
        top_k: int,
        fallback_reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        warn_product_ids = self._get_warn_product_ids(critique)

        safe_items = [
            item
            for item in ranking_result
            if str(self._get_item_value(item, "product_id")) not in warn_product_ids
        ]

        risky_items = [
            item
            for item in ranking_result
            if str(self._get_item_value(item, "product_id")) in warn_product_ids
        ]

        recommended_items = safe_items[:top_k]

        lines: List[str] = []

        lines.append("# 智购搜导推荐结果")
        lines.append("")
        lines.append("## 用户需求")
        lines.append("")
        lines.append(f"你搜索的是：**{query}**")
        lines.append("")
        lines.append("我会优先推荐经过排序和审查后更匹配的商品；被 Critic Agent 标记为疑似配件、字段证据不足或类型偏移的商品不会进入主推荐。")
        lines.append("")

        if fallback_reason:
            lines.append("> 说明：本次 LLM 导购生成不可用，已自动回退到模板导购回答。")
            lines.append(f"> 回退原因：`{fallback_reason}`")
            lines.append("")

        if recommended_items:
            lines.append("## Top 推荐商品")
            lines.append("")

            for idx, item in enumerate(recommended_items, start=1):
                title = self._safe_text(
                    self._get_item_value(item, "product_title"),
                    max_len=180,
                )
                product_id = self._get_item_value(item, "product_id")
                brand = self._safe_text(
                    self._get_item_value(item, "product_brand"),
                    max_len=80,
                )
                color = self._safe_text(
                    self._get_item_value(item, "product_color"),
                    max_len=80,
                )
                final_score = self._as_float(item.get("final_score"))
                vector_score = self._as_float(item.get("vector_score", item.get("score")))

                lines.append(f"### {idx}. {title}")
                lines.append("")
                lines.append(f"- 商品 ID：`{product_id}`")

                if brand:
                    lines.append(f"- 品牌：{brand}")

                if color:
                    lines.append(f"- 颜色：{color}")

                lines.append(f"- 综合排序分：{final_score:.4f}")
                lines.append(f"- 向量召回分：{vector_score:.4f}")
                lines.append(f"- 推荐理由：{self._build_reason(item)}")
                lines.append("")
                lines.append("字段证据：")

                evidence = self._evidence_summary(item)

                for e in evidence[:4]:
                    lines.append(f"- {e}")

                lines.append("")
        else:
            lines.append("## 推荐结果")
            lines.append("")
            lines.append("当前候选商品都存在一定风险，例如类型偏移、字段证据不足或疑似配件。建议补充更明确的需求后重新搜索。")
            lines.append("")

        if risky_items:
            lines.append("## 被审查拦截或需要谨慎看的商品")
            lines.append("")

            for item in risky_items[:3]:
                title = self._safe_text(
                    self._get_item_value(item, "product_title"),
                    max_len=180,
                )
                product_id = self._get_item_value(item, "product_id")

                lines.append(f"- `{product_id}`：{title}")

            lines.append("")

        if critique.get("need_clarification"):
            lines.append("## 建议补充信息")
            lines.append("")

            questions = critique.get("clarification_questions") or []

            if questions:
                for q in questions:
                    lines.append(f"- {q}")
            else:
                lines.append("- 可以补充预算、品牌、尺寸、颜色、使用场景等信息，以便进一步提高推荐准确性。")

            lines.append("")

        lines.append("## 说明")
        lines.append("")
        lines.append("本回答基于商品标题、描述、bullet point、品牌、颜色等字段生成；ESCI label 仅用于离线评估，不参与在线排序或推荐解释。")

        final_answer = "\n".join(lines)

        return {
            "final_answer": final_answer,
            "recommended_items": [
                {
                    "product_id": self._get_item_value(item, "product_id"),
                    "title": self._get_item_value(item, "product_title"),
                    "reason": self._build_reason(item),
                }
                for item in recommended_items
            ],
            "recommended_count": len(recommended_items),
            "risky_count": len(risky_items),
        }

    def run(
        self,
        query: str,
        ranking_result: List[Dict[str, Any]],
        critique: Dict[str, Any],
        intent_data: Optional[Dict[str, Any]] = None,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        context = self._build_llm_context(
            query=query,
            ranking_result=ranking_result,
            critique=critique,
            intent_data=intent_data,
            top_k=top_k,
        )

        prompt = self._build_llm_prompt(context)

        if self.llm is None:
            template_result = self._build_template_answer(
                query=query,
                ranking_result=ranking_result,
                critique=critique,
                top_k=top_k,
                fallback_reason=f"llm_init_failed: {self.llm_init_error}",
            )

            return {
                "query": query,
                "final_answer": template_result["final_answer"],
                "recommended_items": template_result["recommended_items"],
                "recommended_count": template_result["recommended_count"],
                "risky_count": template_result["risky_count"],
                "critic_status": critique.get("overall_status"),
                "generation_mode": "template_fallback",
                "llm_used": False,
                "llm_error": f"llm_init_failed: {self.llm_init_error}",
                "llm_context": context,
                "llm_prompt": prompt,
                "llm_raw_response": None,
                "llm_structured_response": None,
            }

        try:
            raw_response = self.llm.generate(prompt)
        except Exception as exc:
            template_result = self._build_template_answer(
                query=query,
                ranking_result=ranking_result,
                critique=critique,
                top_k=top_k,
                fallback_reason=f"llm_generate_failed: {repr(exc)}",
            )

            return {
                "query": query,
                "final_answer": template_result["final_answer"],
                "recommended_items": template_result["recommended_items"],
                "recommended_count": template_result["recommended_count"],
                "risky_count": template_result["risky_count"],
                "critic_status": critique.get("overall_status"),
                "generation_mode": "template_fallback",
                "llm_used": False,
                "llm_error": f"llm_generate_failed: {repr(exc)}",
                "llm_context": context,
                "llm_prompt": prompt,
                "llm_raw_response": None,
                "llm_structured_response": None,
            }

        parsed = self._extract_json_object(raw_response)

        if parsed is None:
            template_result = self._build_template_answer(
                query=query,
                ranking_result=ranking_result,
                critique=critique,
                top_k=top_k,
                fallback_reason="llm_returned_non_json",
            )

            return {
                "query": query,
                "final_answer": template_result["final_answer"],
                "recommended_items": template_result["recommended_items"],
                "recommended_count": template_result["recommended_count"],
                "risky_count": template_result["risky_count"],
                "critic_status": critique.get("overall_status"),
                "generation_mode": "template_fallback",
                "llm_used": False,
                "llm_error": "llm_returned_non_json",
                "llm_context": context,
                "llm_prompt": prompt,
                "llm_raw_response": raw_response,
                "llm_structured_response": None,
            }

        validated = self._validate_llm_output(parsed=parsed, context=context)

        if not validated.get("valid"):
            template_result = self._build_template_answer(
                query=query,
                ranking_result=ranking_result,
                critique=critique,
                top_k=top_k,
                fallback_reason=f"llm_output_invalid: {validated.get('reason')}",
            )

            return {
                "query": query,
                "final_answer": template_result["final_answer"],
                "recommended_items": template_result["recommended_items"],
                "recommended_count": template_result["recommended_count"],
                "risky_count": template_result["risky_count"],
                "critic_status": critique.get("overall_status"),
                "generation_mode": "template_fallback",
                "llm_used": False,
                "llm_error": f"llm_output_invalid: {validated.get('reason')}",
                "llm_context": context,
                "llm_prompt": prompt,
                "llm_raw_response": raw_response,
                "llm_structured_response": parsed,
            }

        return {
            "query": query,
            "final_answer": validated["answer"],
            "recommended_items": validated["recommended_items"],
            "recommended_count": len(validated["recommended_items"]),
            "risky_count": len(context.get("risky_items", [])),
            "critic_status": critique.get("overall_status"),
            "generation_mode": "llm_grounded_generation",
            "llm_used": True,
            "llm_error": None,
            "llm_context": context,
            "llm_prompt": prompt,
            "llm_raw_response": raw_response,
            "llm_structured_response": parsed,
            "risk_notes": validated.get("risk_notes", []),
            "no_recommendation_reason": validated.get("no_recommendation_reason"),
        }

    def to_artifact(
        self,
        task_id: str,
        data: Dict[str, Any],
    ) -> Artifact:
        return Artifact(
            name="final_answer.md",
            task_id=task_id,
            data=data,
            created_by=self.name,
        )