from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Tuple


SearchResult = Dict[str, Any]
MergeKey = Tuple[str, str]


def _is_missing(value: Any) -> bool:
    if value is None:
        return True

    try:
        if isinstance(value, float) and math.isnan(value):
            return True
    except Exception:
        pass

    text = str(value).strip()
    if not text:
        return True

    if text.lower() in {"nan", "none", "null"}:
        return True

    return False


def _clean_key_value(value: Any) -> str:
    if _is_missing(value):
        return ""
    return str(value).strip()


def _get_payload(item: SearchResult) -> Dict[str, Any]:
    payload = item.get("payload") or {}
    if isinstance(payload, dict):
        return payload
    return {}


def _get_merge_key(item: SearchResult) -> MergeKey:
    """
    融合合并 key：

    1. 优先使用 payload.product_id
    2. 如果没有 product_id，再 fallback 到 item.id

    注意：
    - 内部用二元组区分 product_id 和 id，避免字符串碰撞。
    - 输出结果中不暴露这个内部 key。
    """
    payload = _get_payload(item)

    product_id = _clean_key_value(payload.get("product_id"))
    if product_id:
        return ("product_id", product_id)

    item_id = _clean_key_value(item.get("id"))
    if item_id:
        return ("id", item_id)

    # 极端兜底：理论上不应该发生。
    # 如果某条结果既没有 product_id 也没有 id，就只能认为它无法和其他结果合并。
    return ("missing", str(id(item)))


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None

    try:
        score = float(value)
    except Exception:
        return None

    if math.isnan(score) or math.isinf(score):
        return None

    return score


def _new_candidate(item: SearchResult) -> SearchResult:
    payload = _get_payload(item)

    return {
        "id": item.get("id"),
        "score": 0.0,
        "payload": dict(payload),
        "fusion_debug": {
            "dense_rank": None,
            "bm25_rank": None,
            "dense_score": None,
            "bm25_score": None,
            "fusion_method": None,
        },
    }


def _ensure_candidate(
    candidates: Dict[MergeKey, SearchResult],
    key: MergeKey,
    item: SearchResult,
) -> SearchResult:
    if key not in candidates:
        candidates[key] = _new_candidate(item)
        return candidates[key]

    candidate = candidates[key]

    # 不丢 payload：如果已有 payload 为空，新 item 有 payload，则补上。
    if not candidate.get("payload") and _get_payload(item):
        candidate["payload"] = dict(_get_payload(item))

    # 不丢 id：如果已有 id 为空，新 item 有 id，则补上。
    if candidate.get("id") is None and item.get("id") is not None:
        candidate["id"] = item.get("id")

    return candidate


def _prepare_candidates(
    dense_results: Iterable[SearchResult],
    bm25_results: Iterable[SearchResult],
) -> Dict[MergeKey, SearchResult]:
    candidates: Dict[MergeKey, SearchResult] = {}

    for rank, item in enumerate(dense_results, start=1):
        key = _get_merge_key(item)
        candidate = _ensure_candidate(candidates, key, item)
        debug = candidate["fusion_debug"]

        # 如果同一路里重复出现同一个 product_id，只保留更靠前的排名。
        old_rank = debug.get("dense_rank")
        if old_rank is None or rank < old_rank:
            debug["dense_rank"] = rank
            debug["dense_score"] = _safe_float(item.get("score"))

    for rank, item in enumerate(bm25_results, start=1):
        key = _get_merge_key(item)
        candidate = _ensure_candidate(candidates, key, item)
        debug = candidate["fusion_debug"]

        old_rank = debug.get("bm25_rank")
        if old_rank is None or rank < old_rank:
            debug["bm25_rank"] = rank
            debug["bm25_score"] = _safe_float(item.get("score"))

    return candidates


def _best_rank_for_tie_break(item: SearchResult) -> int:
    debug = item.get("fusion_debug") or {}

    ranks = [
        rank
        for rank in [debug.get("dense_rank"), debug.get("bm25_rank")]
        if rank is not None
    ]

    if not ranks:
        return 10**9

    return min(int(rank) for rank in ranks)


def _overlap_flag_for_tie_break(item: SearchResult) -> int:
    """
    排序兜底：
    - 同分时，两路都召回的商品稍微优先。
    - 注意这不是额外加分，只是完全同分时的稳定排序规则。
    """
    debug = item.get("fusion_debug") or {}

    has_dense = debug.get("dense_rank") is not None
    has_bm25 = debug.get("bm25_rank") is not None

    return 0 if has_dense and has_bm25 else 1


def _sort_and_trim(
    candidates: Dict[MergeKey, SearchResult],
    top_k: int,
) -> List[SearchResult]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")

    items = list(candidates.items())

    items.sort(
        key=lambda pair: (
            -float(pair[1].get("score", 0.0)),
            _overlap_flag_for_tie_break(pair[1]),
            _best_rank_for_tie_break(pair[1]),
            str(pair[0]),
        )
    )

    return [item for _, item in items[:top_k]]


def fuse_by_rrf(
    dense_results: List[SearchResult],
    bm25_results: List[SearchResult],
    top_k: int = 5,
    k: int = 60,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> List[SearchResult]:
    """
    倒数排名融合。

    适用场景：
    - Dense 分数和 BM25 分数不在同一空间
    - 不希望直接比较两路原始分数
    - 只相信每一路内部排名

    公式：
    final_score += weight / (k + rank)

    其中：
    - rank 从 1 开始
    - k 默认 60，用于降低头部排名差异的过度影响
    """
    if k <= 0:
        raise ValueError("k must be greater than 0.")

    candidates = _prepare_candidates(
        dense_results=dense_results or [],
        bm25_results=bm25_results or [],
    )

    for candidate in candidates.values():
        debug = candidate["fusion_debug"]
        debug["fusion_method"] = "rrf"

        final_score = 0.0

        dense_rank = debug.get("dense_rank")
        if dense_rank is not None:
            final_score += float(dense_weight) / (float(k) + float(dense_rank))

        bm25_rank = debug.get("bm25_rank")
        if bm25_rank is not None:
            final_score += float(bm25_weight) / (float(k) + float(bm25_rank))

        candidate["score"] = final_score

    return _sort_and_trim(candidates, top_k=top_k)


def _min_max_normalize_by_key(
    results: List[SearchResult],
) -> Dict[MergeKey, float]:
    if not results:
        return {}

    key_to_score: Dict[MergeKey, float] = {}

    for item in results:
        key = _get_merge_key(item)
        score = _safe_float(item.get("score"))

        if score is None:
            continue

        # 如果同一个 key 重复出现，保留原始分更高的那个。
        if key not in key_to_score or score > key_to_score[key]:
            key_to_score[key] = score

    if not key_to_score:
        return {}

    values = list(key_to_score.values())
    min_score = min(values)
    max_score = max(values)

    if max_score == min_score:
        # 如果全是 0，不给它们虚假的 1 分。
        # 如果全是非 0，说明这一组无法区分强弱，但确实被召回了，统一给 1。
        same_value = 0.0 if max_score == 0 else 1.0
        return {key: same_value for key in key_to_score}

    return {
        key: (score - min_score) / (max_score - min_score)
        for key, score in key_to_score.items()
    }


def fuse_by_weighted_score(
    dense_results: List[SearchResult],
    bm25_results: List[SearchResult],
    top_k: int = 5,
    dense_weight: float = 0.6,
    bm25_weight: float = 0.4,
) -> List[SearchResult]:
    """
    归一化分数加权融合。

    处理方式：
    1. Dense 分数单独做 min-max 归一化
    2. BM25 分数单独做 min-max 归一化
    3. 再按权重求和

    注意：
    - 这个方法只是实验基线。
    - 不要默认认为它一定优于 RRF。
    - 当某一路 TopK 分数分布很窄时，min-max 可能放大噪声。
    """
    candidates = _prepare_candidates(
        dense_results=dense_results or [],
        bm25_results=bm25_results or [],
    )

    dense_norm = _min_max_normalize_by_key(dense_results or [])
    bm25_norm = _min_max_normalize_by_key(bm25_results or [])

    for key, candidate in candidates.items():
        debug = candidate["fusion_debug"]
        debug["fusion_method"] = "weighted_score"

        dense_normalized_score = dense_norm.get(key, 0.0)
        bm25_normalized_score = bm25_norm.get(key, 0.0)

        debug["dense_normalized_score"] = dense_normalized_score
        debug["bm25_normalized_score"] = bm25_normalized_score

        final_score = (
            float(dense_weight) * dense_normalized_score
            + float(bm25_weight) * bm25_normalized_score
        )

        candidate["score"] = final_score

    return _sort_and_trim(candidates, top_k=top_k)


def _self_test() -> None:
    dense_results = [
        {
            "id": 1,
            "score": 0.91,
            "payload": {
                "product_id": "A",
                "product_title": "waterproof bluetooth speaker",
            },
        },
        {
            "id": 2,
            "score": 0.80,
            "payload": {
                "product_id": "B",
                "product_title": "coffee maker",
            },
        },
    ]

    bm25_results = [
        {
            "id": 3,
            "score": 12.0,
            "payload": {
                "product_id": "A",
                "product_title": "waterproof bluetooth speaker",
            },
        },
        {
            "id": 4,
            "score": 8.0,
            "payload": {
                "product_id": "C",
                "product_title": "portable shower speaker",
            },
        },
    ]

    rrf_results = fuse_by_rrf(
        dense_results=dense_results,
        bm25_results=bm25_results,
        top_k=3,
    )

    weighted_results = fuse_by_weighted_score(
        dense_results=dense_results,
        bm25_results=bm25_results,
        top_k=3,
    )

    assert len(rrf_results) == 3
    assert len(weighted_results) == 3

    assert rrf_results[0]["payload"]["product_id"] == "A"
    assert weighted_results[0]["payload"]["product_id"] == "A"

    assert "fusion_debug" in rrf_results[0]
    assert "fusion_debug" in weighted_results[0]

    print("====== FusionTool Self Test Passed ======")
    print("[OK] fuse_by_rrf")
    print("[OK] fuse_by_weighted_score")


if __name__ == "__main__":
    _self_test()
