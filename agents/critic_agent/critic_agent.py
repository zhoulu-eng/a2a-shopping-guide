from __future__ import annotations

from typing import Any, Dict, List, Optional, Set

from a2a_core.artifact import Artifact
from tools.llm_judge_tool import LLMJudgeTool
from tools.ranking_tools import tokenize, normalize_text


ACCESSORY_TERMS = {
    "case",
    "cover",
    "skin",
    "skins",
    "adapter",
    "mount",
    "holder",
    "protector",
    "replacement",
    "parts",
    "part",
    "tool",
    "kit",
    "bag",
    "charger",
    "cable",
    "filter",
    "rod",
    "axle",
}

GENERIC_MATCH_TERMS = {
    "replacement",
    "replace",
    "part",
    "parts",
    "tool",
    "kit",
    "set",
    "pack",
}

CORE_PRODUCT_HINTS = {
    "speaker": {"speaker", "speakers"},
    "speakers": {"speaker", "speakers"},
    "shoe": {"shoe", "shoes", "sneaker", "sneakers"},
    "shoes": {"shoe", "shoes", "sneaker", "sneakers"},
    "sneaker": {"shoe", "shoes", "sneaker", "sneakers"},
    "tire": {"tire", "tires", "wheel", "wheels"},
    "tires": {"tire", "tires", "wheel", "wheels"},
    "wheel": {"tire", "tires", "wheel", "wheels"},
    "wheels": {"tire", "tires", "wheel", "wheels"},
    "lawn": {"lawn", "mower", "mowers"},
    "mower": {"mower", "mowers"},
}


class CriticAgent:
    """
    Critic Agent

    当前升级版职责：
    1. 使用原有规则逻辑做高确定性风险审查
    2. 使用 LLM-as-Judge 做候选商品相关性审查
    3. 合并规则审查与 LLM Judge 审查结果
    4. 输出兼容 GuideAgent 的 critique.json
    5. LLM Judge 不可用时自动退回纯规则审查

    设计原则：
    - 不使用 esci_label
    - 不依赖价格、销量、评论等外部信息
    - 规则审查用于高确定性错误兜底
    - LLM Judge 用于更通用的语义相关性审查
    - 最终只要任一路认为 warn，就保守标记 warn
    """

    def __init__(self):
        self.name = "critic_agent"

        self.llm_judge = None
        self.llm_judge_init_error: Optional[str] = None

        try:
            self.llm_judge = LLMJudgeTool()
        except Exception as exc:
            self.llm_judge_init_error = repr(exc)

    def _get_field(self, item: Dict[str, Any], field: str) -> str:
        if item.get(field) is not None:
            return str(item.get(field) or "")

        payload = item.get("payload", {}) or {}
        return str(payload.get(field) or "")

    def _get_product_id(self, item: Dict[str, Any]) -> str:
        if item.get("product_id") is not None:
            return str(item.get("product_id"))

        payload = item.get("payload", {}) or {}
        return str(payload.get("product_id") or "")

    def _get_features(self, item: Dict[str, Any]) -> Dict[str, Any]:
        return item.get("ranking_features", {}) or {}

    def _query_core_expectations(self, query: str) -> Set[str]:
        query_tokens = set(tokenize(query))

        expectations: Set[str] = set()
        for token in query_tokens:
            if token in CORE_PRODUCT_HINTS:
                expectations |= CORE_PRODUCT_HINTS[token]

        return expectations

    def _is_speaker_accessory_title(self, title: str) -> bool:
        """
        判断 speaker 查询下，标题是否更像配件而不是音箱本体。

        高危：
        - hard case for ...
        - case for ...
        - silicone skin compatible with ...
        - cover for ...

        不高危：
        - portable bluetooth speaker with travel case
        - speaker packed with case
        """
        title_norm = normalize_text(title)

        high_risk_patterns = [
            "hard case for",
            "case for",
            "cover for",
            "skin for",
            "skins for",
            "compatible with",
            "protector for",
            "mount for",
            "holder for",
        ]

        if any(pattern in title_norm for pattern in high_risk_patterns):
            return True

        title_tokens = set(tokenize(title_norm))
        ordered_tokens = tokenize(title_norm)

        starts_with_accessory = False
        if ordered_tokens:
            starts_with_accessory = ordered_tokens[0] in {
                "case",
                "cover",
                "skin",
                "protector",
                "mount",
                "holder",
                "adapter",
            }

        has_speaker_core = bool(title_tokens & {"speaker", "speakers"})
        has_strong_speaker_signal = bool(
            title_tokens
            & {
                "portable",
                "bluetooth",
                "wireless",
                "waterproof",
                "ipx5",
                "ipx7",
                "sound",
                "bass",
                "loud",
            }
        )

        if starts_with_accessory and has_speaker_core and not has_strong_speaker_signal:
            return True

        return False

    def _detect_accessory_risk(
        self,
        query: str,
        title: str,
        bullet: str = "",
        description: str = "",
    ) -> Dict[str, Any]:
        query_tokens = set(tokenize(query))
        title_tokens = set(tokenize(title))
        all_text = normalize_text(" ".join([title, bullet, description]))
        all_tokens = set(tokenize(all_text))

        accessory_hits = sorted(list(all_tokens & ACCESSORY_TERMS))
        core_expectations = self._query_core_expectations(query)

        if not accessory_hits:
            return {
                "has_accessory_risk": False,
                "accessory_terms": [],
                "reason": "",
            }

        if "speaker" in query_tokens or "speakers" in query_tokens:
            if self._is_speaker_accessory_title(title):
                return {
                    "has_accessory_risk": True,
                    "accessory_terms": accessory_hits,
                    "reason": "User appears to search for a speaker, but candidate title looks like a speaker accessory/case.",
                }

            return {
                "has_accessory_risk": False,
                "accessory_terms": accessory_hits,
                "reason": "",
            }

        if {"tire", "tires", "wheel", "wheels"} & query_tokens:
            bad_tire_terms = {"filter", "rod", "axle", "adapter", "case", "cover"}
            if set(accessory_hits) & bad_tire_terms:
                return {
                    "has_accessory_risk": True,
                    "accessory_terms": accessory_hits,
                    "reason": "User appears to search for mower tire/wheel, but candidate may be another replacement part or accessory.",
                }

        has_core_product_word = (
            bool(title_tokens & core_expectations)
            if core_expectations
            else True
        )

        if core_expectations and not has_core_product_word:
            return {
                "has_accessory_risk": True,
                "accessory_terms": accessory_hits,
                "reason": "Candidate contains accessory-related terms but lacks clear core product words in title.",
            }

        return {
            "has_accessory_risk": False,
            "accessory_terms": accessory_hits,
            "reason": "",
        }

    def _detect_generic_only_match(
        self,
        query: str,
        title: str,
    ) -> Dict[str, Any]:
        query_tokens = set(tokenize(query))
        title_tokens = set(tokenize(title))

        overlap = query_tokens & title_tokens

        if not overlap:
            return {
                "has_generic_only_match": True,
                "overlap_terms": [],
                "reason": "Title has no meaningful overlap with query terms.",
            }

        if overlap and overlap.issubset(GENERIC_MATCH_TERMS):
            return {
                "has_generic_only_match": True,
                "overlap_terms": sorted(list(overlap)),
                "reason": "Title only matches generic terms such as replacement/tool/part, not the core product intent.",
            }

        return {
            "has_generic_only_match": False,
            "overlap_terms": sorted(list(overlap)),
            "reason": "",
        }

    def _detect_attribute_mismatch(
        self,
        query: str,
        title: str,
        bullet: str = "",
        description: str = "",
    ) -> Dict[str, Any]:
        """
        检查用户 query 中的明确属性约束是否被商品标题违背。

        MVP 当前保留最常见的服饰/鞋类性别约束：
        - query 包含 women / women's / womens
        - title 明确 men's / mens / for men，且没有 women/womens
        """
        query_norm = normalize_text(query)
        title_norm = normalize_text(title)
        full_text_norm = normalize_text(" ".join([title, bullet, description]))

        query_tokens = set(tokenize(query_norm))
        full_tokens = set(tokenize(full_text_norm))

        query_wants_women = bool(
            query_tokens
            & {
                "woman",
                "women",
                "womens",
                "women's",
                "female",
                "girl",
                "girls",
            }
        )

        query_wants_men = bool(
            query_tokens
            & {
                "man",
                "men",
                "mens",
                "men's",
                "male",
                "boy",
                "boys",
            }
        )

        title_has_women = bool(
            full_tokens
            & {
                "woman",
                "women",
                "womens",
                "female",
                "girl",
                "girls",
            }
        )

        title_has_men = bool(
            full_tokens
            & {
                "man",
                "men",
                "mens",
                "male",
                "boy",
                "boys",
            }
        )

        title_explicit_mens_phrase = (
            "men s" in title_norm
            or "mens" in title_norm
            or "for men" in title_norm
            or "men running" in title_norm
            or "men shoe" in title_norm
            or "men shoes" in title_norm
        )

        title_explicit_womens_phrase = (
            "women s" in title_norm
            or "womens" in title_norm
            or "for women" in title_norm
            or "women running" in title_norm
            or "women shoe" in title_norm
            or "women shoes" in title_norm
        )

        if query_wants_women and title_explicit_mens_phrase and not title_has_women:
            return {
                "has_attribute_mismatch": True,
                "attribute": "gender",
                "reason": "User query specifies women, but candidate appears to be men's-only.",
            }

        if query_wants_men and title_explicit_womens_phrase and not title_has_men:
            return {
                "has_attribute_mismatch": True,
                "attribute": "gender",
                "reason": "User query specifies men, but candidate appears to be women's-only.",
            }

        return {
            "has_attribute_mismatch": False,
            "attribute": "",
            "reason": "",
        }

    def _review_one_by_rule(
        self,
        query: str,
        item: Dict[str, Any],
    ) -> Dict[str, Any]:
        title = self._get_field(item, "product_title")
        bullet = self._get_field(item, "product_bullet_point")
        description = self._get_field(item, "product_description")
        brand = self._get_field(item, "product_brand")
        color = self._get_field(item, "product_color")

        features = self._get_features(item)

        final_score = float(item.get("final_score") or 0.0)
        vector_score = float(
            features.get("vector_score")
            or item.get("vector_score")
            or item.get("score")
            or 0.0
        )
        title_overlap = float(features.get("title_overlap") or 0.0)
        query_coverage = float(features.get("query_coverage") or 0.0)

        issues: List[Dict[str, Any]] = []
        evidence_fields: List[str] = []

        if title:
            evidence_fields.append("product_title")
        if bullet:
            evidence_fields.append("product_bullet_point")
        if description:
            evidence_fields.append("product_description")
        if brand:
            evidence_fields.append("product_brand")
        if color:
            evidence_fields.append("product_color")

        if title_overlap <= 0.25:
            issues.append(
                {
                    "source": "rule",
                    "type": "low_title_overlap",
                    "severity": "medium",
                    "message": "Title has weak lexical overlap with the user query.",
                }
            )

        if query_coverage < 0.25:
            issues.append(
                {
                    "source": "rule",
                    "type": "low_query_coverage",
                    "severity": "medium",
                    "message": "Product fields do not cover enough query terms.",
                }
            )

        if final_score < 0.30:
            issues.append(
                {
                    "source": "rule",
                    "type": "low_final_score",
                    "severity": "medium",
                    "message": "Final ranking score is relatively low.",
                }
            )

        generic_only_match = self._detect_generic_only_match(
            query=query,
            title=title,
        )

        if generic_only_match["has_generic_only_match"]:
            issues.append(
                {
                    "source": "rule",
                    "type": "generic_only_match",
                    "severity": "high",
                    "message": generic_only_match["reason"],
                    "overlap_terms": generic_only_match["overlap_terms"],
                }
            )

        accessory_risk = self._detect_accessory_risk(
            query=query,
            title=title,
            bullet=bullet,
            description=description,
        )

        if accessory_risk["has_accessory_risk"]:
            issues.append(
                {
                    "source": "rule",
                    "type": "possible_accessory_mismatch",
                    "severity": "high",
                    "message": accessory_risk["reason"],
                    "accessory_terms": accessory_risk["accessory_terms"],
                }
            )

        attribute_mismatch = self._detect_attribute_mismatch(
            query=query,
            title=title,
            bullet=bullet,
            description=description,
        )

        if attribute_mismatch["has_attribute_mismatch"]:
            issues.append(
                {
                    "source": "rule",
                    "type": "possible_attribute_mismatch",
                    "severity": "high",
                    "message": attribute_mismatch["reason"],
                    "attribute": attribute_mismatch["attribute"],
                }
            )

        status = "pass"

        if any(issue["severity"] == "high" for issue in issues):
            status = "warn"
        elif len(issues) >= 2:
            status = "warn"

        return {
            "rank": item.get("rank"),
            "product_id": self._get_product_id(item),
            "product_title": title,
            "status": status,
            "rule_status": status,
            "llm_judge_status": None,
            "final_score": round(final_score, 4),
            "vector_score": round(vector_score, 4),
            "title_overlap": round(title_overlap, 4),
            "query_coverage": round(query_coverage, 4),
            "evidence_fields": evidence_fields,
            "issues": issues,
        }

    def _run_rule_critic(
        self,
        query: str,
        ranking_result: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        return [
            self._review_one_by_rule(query=query, item=item)
            for item in ranking_result
        ]

    def _run_llm_judge(
        self,
        query: str,
        ranking_result: List[Dict[str, Any]],
        intent_data: Optional[Dict[str, Any]],
        max_candidates: int,
    ) -> Dict[str, Any]:
        if self.llm_judge is None:
            return {
                "judge_mode": "llm_judge_init_failed",
                "llm_used": False,
                "llm_error": self.llm_judge_init_error,
                "overall_status": "pass",
                "pass_count": 0,
                "warn_count": 0,
                "reviews": [],
                "need_clarification": False,
                "clarification_questions": [],
            }

        try:
            return self.llm_judge.judge_candidates(
                query=query,
                candidates=ranking_result,
                intent_data=intent_data,
                max_candidates=max_candidates,
            )
        except Exception as exc:
            return {
                "judge_mode": "llm_judge_failed",
                "llm_used": False,
                "llm_error": repr(exc),
                "overall_status": "pass",
                "pass_count": 0,
                "warn_count": 0,
                "reviews": [],
                "need_clarification": False,
                "clarification_questions": [],
            }

    def _llm_issue_from_review(self, llm_review: Dict[str, Any]) -> Dict[str, Any]:
        status = str(llm_review.get("status", "warn")).lower()
        severity = str(llm_review.get("severity", "medium")).lower()

        if status == "pass":
            severity = "none"

        return {
            "source": "llm_judge",
            "type": llm_review.get("risk_type", "other"),
            "severity": severity,
            "message": llm_review.get("reason", ""),
            "confidence": llm_review.get("confidence"),
            "matched_evidence": llm_review.get("matched_evidence", []),
            "missing_or_conflicting_evidence": llm_review.get(
                "missing_or_conflicting_evidence",
                [],
            ),
        }

    def _merge_reviews(
        self,
        rule_reviews: List[Dict[str, Any]],
        llm_judge_result: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        llm_reviews = llm_judge_result.get("reviews", []) or {}

        llm_by_product_id = {}

        if isinstance(llm_reviews, list):
            for review in llm_reviews:
                if not isinstance(review, dict):
                    continue

                product_id = review.get("product_id")
                if product_id is None:
                    continue

                llm_by_product_id[str(product_id)] = review

        merged_reviews: List[Dict[str, Any]] = []

        for rule_review in rule_reviews:
            product_id = str(rule_review.get("product_id") or "")
            llm_review = llm_by_product_id.get(product_id)

            merged = dict(rule_review)
            issues = list(merged.get("issues", []) or [])

            rule_status = str(rule_review.get("status", "pass")).lower()
            llm_status = None

            if llm_review is not None:
                llm_status = str(llm_review.get("status", "warn")).lower()
                merged["llm_judge_status"] = llm_status
                merged["llm_judge_risk_type"] = llm_review.get("risk_type")
                merged["llm_judge_confidence"] = llm_review.get("confidence")
                merged["llm_judge_reason"] = llm_review.get("reason")
                merged["llm_judge_matched_evidence"] = llm_review.get(
                    "matched_evidence",
                    [],
                )
                merged["llm_judge_missing_or_conflicting_evidence"] = llm_review.get(
                    "missing_or_conflicting_evidence",
                    [],
                )

                if llm_status == "warn":
                    issues.append(self._llm_issue_from_review(llm_review))

            else:
                merged["llm_judge_status"] = None

            if rule_status == "warn" or llm_status == "warn":
                merged["status"] = "warn"
            else:
                merged["status"] = "pass"

            merged["rule_status"] = rule_status
            merged["issues"] = issues

            merged_reviews.append(merged)

        return merged_reviews

    def _build_clarification_questions(
        self,
        warn_count: int,
        review_count: int,
        llm_judge_result: Dict[str, Any],
    ) -> List[str]:
        questions: List[str] = []

        llm_questions = llm_judge_result.get("clarification_questions", [])
        if isinstance(llm_questions, list):
            for question in llm_questions:
                if question and str(question).strip():
                    questions.append(str(question).strip())

        if warn_count >= max(2, review_count // 2):
            questions.append(
                "Do you have stricter requirements such as brand, budget, size, gender, color, or exact product type?"
            )

        deduped = []
        seen = set()

        for question in questions:
            if question not in seen:
                seen.add(question)
                deduped.append(question)

        return deduped

    def run(
        self,
        query: str,
        ranking_result: List[Dict[str, Any]],
        intent_data: Optional[Dict[str, Any]] = None,
        use_llm_judge: bool = True,
        llm_judge_max_candidates: int = 5,
    ) -> Dict[str, Any]:
        ranking_result = ranking_result or []

        rule_reviews = self._run_rule_critic(
            query=query,
            ranking_result=ranking_result,
        )

        if use_llm_judge:
            llm_judge_result = self._run_llm_judge(
                query=query,
                ranking_result=ranking_result,
                intent_data=intent_data,
                max_candidates=llm_judge_max_candidates,
            )
        else:
            llm_judge_result = {
                "judge_mode": "disabled",
                "llm_used": False,
                "llm_error": None,
                "overall_status": "pass",
                "pass_count": 0,
                "warn_count": 0,
                "reviews": [],
                "need_clarification": False,
                "clarification_questions": [],
            }

        merged_reviews = self._merge_reviews(
            rule_reviews=rule_reviews,
            llm_judge_result=llm_judge_result,
        )

        warn_count = sum(1 for r in merged_reviews if r["status"] == "warn")
        pass_count = sum(1 for r in merged_reviews if r["status"] == "pass")

        overall_status = "pass" if warn_count == 0 else "warn"

        clarification_questions = self._build_clarification_questions(
            warn_count=warn_count,
            review_count=len(merged_reviews),
            llm_judge_result=llm_judge_result,
        )

        need_clarification = bool(clarification_questions)

        return {
            "query": query,
            "critic_mode": "rule_and_llm_judge" if use_llm_judge else "rule_only",
            "overall_status": overall_status,
            "pass_count": pass_count,
            "warn_count": warn_count,
            "need_clarification": need_clarification,
            "clarification_questions": clarification_questions,
            "reviews": merged_reviews,
            "rule_reviews": rule_reviews,
            "llm_judge_result": llm_judge_result,
            "llm_judge_summary": {
                "judge_mode": llm_judge_result.get("judge_mode"),
                "llm_used": llm_judge_result.get("llm_used", False),
                "llm_error": llm_judge_result.get("llm_error"),
                "overall_status": llm_judge_result.get("overall_status"),
                "pass_count": llm_judge_result.get("pass_count", 0),
                "warn_count": llm_judge_result.get("warn_count", 0),
            },
        }

    def to_artifact(
        self,
        task_id: str,
        data: Dict[str, Any],
    ) -> Artifact:
        return Artifact(
            name="critique.json",
            task_id=task_id,
            data=data,
            created_by=self.name,
        )