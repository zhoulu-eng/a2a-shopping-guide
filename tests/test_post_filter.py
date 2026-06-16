"""
Unit tests for tools.post_filter_tool (后过滤基础函数)

覆盖：
- clean_text / normalize_text
- has_word / has_phrase
- check_required_terms
- check_forbidden_terms
- forbidden_term_hit
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tools.post_filter_tool import (
    check_forbidden_terms,
    check_required_terms,
    clean_text,
    forbidden_term_hit,
    has_phrase,
    has_word,
    normalize_text,
)


class TestCleanNormalize:
    def test_clean_text_none(self):
        assert clean_text(None) == ""

    def test_clean_text_nan_string(self):
        assert clean_text("nan") == ""
        assert clean_text("None") == ""
        assert clean_text("null") == ""

    def test_clean_text_collapses_whitespace(self):
        assert clean_text("hello   world\n\n") == "hello world"

    def test_normalize_lowercase_and_strip_punct(self):
        assert normalize_text("iPhone-12_Case!") == "iphone 12 case"


class TestHasWord:
    def test_exact_word(self):
        assert has_word("Apple iPhone 12", "iPhone") is True

    def test_substring_not_word_boundary(self):
        # "iphones" 不应匹配 "iphone" 作为完整词
        assert has_word("iphones for sale", "iphone") is False

    def test_case_insensitive(self):
        assert has_word("apple iPhone", "APPLE") is True

    def test_empty(self):
        assert has_word("anything", "") is False
        assert has_word("", "word") is False


class TestHasPhrase:
    def test_multi_word_phrase(self):
        assert has_phrase("iPhone 12 Phone Case", "iPhone 12") is True

    def test_partial_no_match(self):
        assert has_phrase("iPhone 12", "iPhone 12 Pro") is False


class TestCheckRequiredTerms:
    def test_no_required_terms_returns_empty(self):
        violations = check_required_terms({}, "iPhone Case", "Apple iPhone Case")
        assert violations == []

    def test_term_missing_returns_violation(self):
        constraints = {"required_terms": ["wireless"]}
        violations = check_required_terms(
            constraints,
            "Bluetooth Speaker",
            "Bluetooth Speaker with Mic",
        )
        # 返回格式是 "missing_required_term:<term>"
        assert any("wireless" in v for v in violations)

    def test_term_present_no_violation(self):
        constraints = {"required_terms": ["bluetooth"]}
        violations = check_required_terms(
            constraints,
            "Bluetooth Speaker",
            "Bluetooth Speaker with Mic",
        )
        assert violations == []


class TestCheckForbiddenTerms:
    def test_no_forbidden_terms(self):
        violations = check_forbidden_terms({}, "iPhone Case", "Apple iPhone Case")
        assert violations == []

    def test_forbidden_term_in_title_is_violation(self):
        constraints = {"forbidden_terms": ["cover"]}
        violations = check_forbidden_terms(
            constraints,
            "Phone Case Cover",
            "Phone Case Cover for iPhone",
        )
        # 返回格式是 "hit_forbidden_term:<term>"
        assert any("cover" in v for v in violations)


class TestForbiddenTermHit:
    def test_hit_in_title(self):
        assert forbidden_term_hit("cover", "iPhone Cover", "anything") is True

    def test_hit_in_compact(self):
        # forbidden_term_hit 对单词类 term 只查 title
        # 多词短语 term 才会查 compact_text
        assert forbidden_term_hit("wireless charging", "iPhone 12", "Wireless Charging iPhone") is True

    def test_no_hit(self):
        assert forbidden_term_hit("wireless", "iPhone 12 Case", "Apple Brand") is False
