"""
Unit tests for tools.fusion_tool (RRF 融合)

覆盖：
- 融合后的排序方向
- 相同 product_id 的合并
- 缺失 product_id 时的 fallback（id 字段）
- top_k 截断
- dense / bm25 任一路为空时仍能输出
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tools.fusion_tool import fuse_by_rrf


def _make(item_id, product_id, score, source):
    return {
        "id": item_id,
        "score": score,
        "payload": {"product_id": product_id},
        "source": source,
    }


class TestFuseByRRF:
    def test_basic_fusion_orders_by_rrf(self):
        dense = [
            _make("d1", "P1", 0.9, "dense"),
            _make("d2", "P2", 0.8, "dense"),
        ]
        bm25 = [
            _make("b1", "P2", 5.0, "bm25"),
            _make("b2", "P3", 3.0, "bm25"),
        ]
        result = fuse_by_rrf(dense, bm25, top_k=5)

        # P2 在两路都出现，应排在最前
        product_ids = [
            r.get("payload", {}).get("product_id") or r.get("id")
            for r in result
        ]
        assert product_ids[0] == "P2"

    def test_dedup_by_product_id(self):
        # P1 在两路都出现，应只保留 1 条
        dense = [_make("d1", "P1", 0.9, "dense")]
        bm25 = [_make("b1", "P1", 5.0, "bm25")]
        result = fuse_by_rrf(dense, bm25, top_k=10)
        p1_count = sum(
            1 for r in result
            if (r.get("payload", {}).get("product_id") or r.get("id")) == "P1"
        )
        assert p1_count == 1

    def test_top_k_truncation(self):
        dense = [_make(f"d{i}", f"P{i}", 0.9 - i * 0.01, "dense") for i in range(10)]
        bm25 = [_make(f"b{i}", f"P{i + 100}", 5.0 - i, "bm25") for i in range(10)]
        result = fuse_by_rrf(dense, bm25, top_k=3)
        assert len(result) == 3

    def test_dense_only(self):
        dense = [_make(f"d{i}", f"P{i}", 0.9 - i * 0.01, "dense") for i in range(5)]
        result = fuse_by_rrf(dense, [], top_k=3)
        assert len(result) == 3

    def test_bm25_only(self):
        bm25 = [_make(f"b{i}", f"P{i}", 5.0 - i, "bm25") for i in range(5)]
        result = fuse_by_rrf([], bm25, top_k=3)
        assert len(result) == 3

    def test_both_empty(self):
        result = fuse_by_rrf([], [], top_k=5)
        assert result == []

    def test_fallback_to_id_when_no_product_id(self):
        # 没有 product_id，应该用 item.id 作为 merge key
        dense = [{"id": "A", "score": 0.9, "payload": {}}]
        bm25 = [{"id": "A", "score": 5.0, "payload": {}}]
        result = fuse_by_rrf(dense, bm25, top_k=5)
        assert len(result) == 1
