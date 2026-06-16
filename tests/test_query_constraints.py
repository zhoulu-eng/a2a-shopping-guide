"""
Unit tests for tools.query_constraint_tool (query 约束解析)

parse_query_constraints(query) -> Dict
- core_product_terms
- required_terms / forbidden_terms
- model_constraints / attribute_constraints
- soft_terms

注意：这些断言基于实际规则的输出，而不是期望的"完美"输出。
规则驱动的解析器对不同 query 行为不同，测试关注稳定可观察的行为。
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tools.query_constraint_tool import parse_query_constraints


class TestParseConstraints:
    def test_returns_dict_with_expected_keys(self):
        result = parse_query_constraints("iphone 12 phone case")
        assert isinstance(result, dict)
        for key in [
            "query", "core_product_terms", "required_terms",
            "forbidden_terms", "model_constraints",
            "attribute_constraints", "soft_terms",
        ]:
            assert key in result

    def test_core_product_term_present_for_known_category(self):
        # iphone phone case 规则应识别出 case 为核心商品
        result = parse_query_constraints("iphone 12 phone case")
        assert "case" in result["core_product_terms"]

    def test_iphone_rule_extracts_model(self):
        result = parse_query_constraints("iphone 12 phone case")
        model = result.get("model_constraints", {})
        # iphone 12 rule 触发时 model_constraints 至少包含 brand_family=iphone
        assert model.get("brand_family") == "iphone"

    def test_empty_query_no_exception(self):
        # 空 query 不应抛异常
        result = parse_query_constraints("")
        assert isinstance(result, dict)
        assert result["core_product_terms"] == []
        assert result["required_terms"] == []

    def test_whitespace_query_safe(self):
        result = parse_query_constraints("   ")
        assert isinstance(result, dict)

    def test_speaker_rule_attribute_extraction(self):
        # speaker 规则会把 bluetooth 识别为 attribute / soft_term
        result = parse_query_constraints("wireless bluetooth speaker")
        attributes = result.get("attribute_constraints", {}) or {}
        soft = result.get("soft_terms", []) or []
        # bluetooth 至少应出现在 attributes 或 soft_terms 之一
        assert "bluetooth" in attributes or "bluetooth" in soft

    def test_shoes_rule_core_product(self):
        result = parse_query_constraints("running shoes for women")
        assert "shoe" in result["core_product_terms"]

    def test_forbidden_terms_list_is_list(self):
        result = parse_query_constraints("iphone 12 case")
        assert isinstance(result["forbidden_terms"], list)

    def test_required_terms_list_is_list(self):
        result = parse_query_constraints("iphone 12 case")
        assert isinstance(result["required_terms"], list)
