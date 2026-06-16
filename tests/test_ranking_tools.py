"""
Unit tests for tools.ranking_tools

覆盖：
- normalize_text / tokenize / token_set
- overlap_score / exact_phrase_bonus
- compute_ranking_features / compute_final_score
- rerank_candidates (排序方向)
- explain_ranking (输出字段完整)
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tools.ranking_tools import (
    compute_final_score,
    compute_ranking_features,
    exact_phrase_bonus,
    explain_ranking,
    normalize_text,
    overlap_score,
    rerank_candidates,
    token_set,
    tokenize,
)


# ===============================
# normalize_text / tokenize
# ===============================
class TestNormalize:
    def test_lowercase_and_strip_html(self):
        assert normalize_text("<b>Hello</b> World") == "hello world"

    def test_collapse_whitespace_and_strip_punct(self):
        assert normalize_text("Hello,  World!!!") == "hello world"

    def test_none_safe(self):
        assert normalize_text(None) == ""

    def test_tokenize_removes_stopwords(self):
        tokens = tokenize("a pack of tires for the car")
        # STOPWORDS: a / of / the / for
        # simple_stem 对 len>3 + ies/es 先去后缀
        # "tires" (len 5) -> 去 "es" -> "tir"
        assert "tir" in tokens
        assert "car" in tokens
        assert "a" not in tokens
        assert "the" not in tokens
        assert "of" not in tokens

    def test_tokenize_stem_singular_plural(self):
        # speakers (len 8) -> 去 s -> speaker
        # tires (len 5) -> 去 es -> tir
        assert "speaker" in tokenize("bluetooth speakers")
        assert "tir" in tokenize("all-season tires")

    def test_token_set_is_unique(self):
        toks = token_set("speaker speaker speaker")
        assert toks == {"speaker"}


# ===============================
# overlap_score / exact_phrase_bonus
# ===============================
class TestOverlap:
    def test_overlap_empty_query(self):
        assert overlap_score(set(), "anything") == 0.0

    def test_overlap_partial(self):
        q = token_set("wireless bluetooth speaker")
        score = overlap_score(q, "Bluetooth Speaker with Mic")
        # bluetooth / speaker 都命中
        assert 0.0 < score < 1.0

    def test_overlap_full(self):
        q = token_set("iphone case")
        assert overlap_score(q, "iPhone 12 Case Cover") == 1.0

    def test_phrase_bonus_exact(self):
        assert exact_phrase_bonus("iPhone 12", "Apple iPhone 12 Pro Case") == 1.0

    def test_phrase_bonus_no_match(self):
        assert exact_phrase_bonus("iPhone 12", "Samsung Galaxy S22") == 0.0

    def test_phrase_bonus_empty(self):
        assert exact_phrase_bonus("", "anything") == 0.0
        assert exact_phrase_bonus("anything", "") == 0.0


# ===============================
# compute_ranking_features
# ===============================
def _make_candidate(product_id, title, brand="", vector_score=0.5):
    return {
        "id": product_id,
        "score": vector_score,
        "payload": {
            "product_id": product_id,
            "product_title": title,
            "product_brand": brand,
            "product_bullet_point": "",
            "product_description": "",
        },
    }


class TestRankingFeatures:
    def test_features_keys(self):
        cand = _make_candidate("P1", "iPhone 12 Case")
        features = compute_ranking_features("iPhone 12 case", cand)
        expected_keys = {
            "vector_score", "title_overlap", "bullet_overlap",
            "description_overlap", "brand_overlap", "color_overlap",
            "product_text_overlap", "title_phrase_bonus",
            "product_text_phrase_bonus", "query_coverage",
        }
        assert set(features.keys()) == expected_keys

    def test_title_phrase_bonus_high(self):
        cand = _make_candidate("P1", "iPhone 12 Phone Case")
        features = compute_ranking_features("iPhone 12 case", cand)
        # exact_phrase_bonus: query 完整出现在 title 中则 1.0
        # "iPhone 12 case" 应出现在 "iPhone 12 Phone Case"（normalize 后）
        # 实际 title normalize 后是 "iphone 12 phone case"，query 是 "iphone 12 case"
        # 这里 phrase 不完全匹配；但仍有部分 title_overlap
        # 测试只验证 phrase_bonus 是 [0, 1] 之间
        assert 0.0 <= features["title_phrase_bonus"] <= 1.0
        assert features["title_phrase_bonus"] < 1.0  # 不完全 phrase 匹配

    def test_title_phrase_bonus_exact(self):
        cand = _make_candidate("P1", "iPhone 12 Case")
        features = compute_ranking_features("iPhone 12 case", cand)
        # 标题就是 "iPhone 12 Case" → normalize 后与 query 完全一致
        assert features["title_phrase_bonus"] == 1.0

    def test_title_overlap_one(self):
        cand = _make_candidate("P1", "iPhone 12 Case")
        features = compute_ranking_features("iPhone 12 case", cand)
        assert features["title_overlap"] == 1.0


# ===============================
# compute_final_score
# ===============================
class TestFinalScore:
    def test_final_score_in_range(self):
        features = {
            "vector_score": 0.8,
            "title_overlap": 1.0,
            "bullet_overlap": 0.5,
            "description_overlap": 0.3,
            "product_text_overlap": 0.4,
            "title_phrase_bonus": 1.0,
            "product_text_phrase_bonus": 0.5,
        }
        score = compute_final_score(features)
        # 权重和 = 0.35+0.30+0.12+0.08+0.05+0.05+0.05 = 1.00
        # 期望上限 = 1.0，下限 = 0.0
        assert 0.0 <= score <= 1.0

    def test_final_score_higher_for_better_match(self):
        # 完全匹配 vs 弱匹配
        good_features = {
            "vector_score": 0.9,
            "title_overlap": 1.0,
            "bullet_overlap": 1.0,
            "description_overlap": 0.0,
            "product_text_overlap": 1.0,
            "title_phrase_bonus": 1.0,
            "product_text_phrase_bonus": 1.0,
        }
        bad_features = {
            "vector_score": 0.4,
            "title_overlap": 0.0,
            "bullet_overlap": 0.0,
            "description_overlap": 0.0,
            "product_text_overlap": 0.0,
            "title_phrase_bonus": 0.0,
            "product_text_phrase_bonus": 0.0,
        }
        assert compute_final_score(good_features) > compute_final_score(bad_features)


# ===============================
# rerank_candidates
# ===============================
class TestRerank:
    def test_rerank_orders_by_final_score_desc(self):
        cands = [
            _make_candidate("P1", "Random Wood Chair", vector_score=0.3),
            _make_candidate("P2", "iPhone 12 Phone Case", vector_score=0.8),
            _make_candidate("P3", "iPhone 12 Clear Case Cover", vector_score=0.7),
        ]
        reranked = rerank_candidates("iPhone 12 case", cands, top_k=3)
        # P2 / P3 都强匹配，应排在 P1 之前
        ids = [c["payload"]["product_id"] for c in reranked]
        assert ids[0] != "P1"

    def test_rerank_respects_top_k(self):
        cands = [_make_candidate(f"P{i}", "iPhone case") for i in range(10)]
        reranked = rerank_candidates("iPhone case", cands, top_k=3)
        assert len(reranked) == 3

    def test_rerank_attaches_features_and_final_score(self):
        cand = _make_candidate("P1", "iPhone 12 Case")
        reranked = rerank_candidates("iPhone 12 case", [cand])
        assert "ranking_features" in reranked[0]
        assert "final_score" in reranked[0]
        assert isinstance(reranked[0]["final_score"], float)


# ===============================
# explain_ranking
# ===============================
class TestExplain:
    def test_explain_returns_required_fields(self):
        cand = _make_candidate("P1", "iPhone 12 Case")
        reranked = rerank_candidates("iPhone 12 case", [cand])
        explanation = explain_ranking(reranked[0])
        for key in [
            "product_id", "title", "brand",
            "vector_score", "title_overlap", "bullet_overlap",
            "description_overlap", "query_coverage", "final_score",
        ]:
            assert key in explanation

    def test_explain_rounds_scores(self):
        cand = _make_candidate("P1", "iPhone 12 Case", vector_score=0.87654321)
        reranked = rerank_candidates("iPhone 12 case", [cand])
        explanation = explain_ranking(reranked[0])
        # 保留 4 位小数
        assert explanation["vector_score"] == round(0.87654321, 4)
