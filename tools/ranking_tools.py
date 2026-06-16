import re
from typing import Any, Dict, List, Set


STOPWORDS = {
    "a", "an", "the", "for", "with", "without", "and", "or", "of", "to", "in",
    "on", "by", "from", "is", "are", "be", "this", "that", "these", "those",
    "pack", "set", "pcs", "pc", "new",
}


def normalize_text(text: Any) -> str:
    if text is None:
        return ""

    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def simple_stem(token: str) -> str:
    """
    轻量词形归一，不引入 nltk/spacy。
    目标是让 tire/tires, shoe/shoes, speaker/speakers 能弱匹配。
    """
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"

    if len(token) > 3 and token.endswith("es"):
        return token[:-2]

    if len(token) > 3 and token.endswith("s"):
        return token[:-1]

    return token


def tokenize(text: Any) -> List[str]:
    normalized = normalize_text(text)
    tokens = normalized.split()

    results = []
    for token in tokens:
        if token in STOPWORDS:
            continue
        token = simple_stem(token)
        if len(token) >= 2:
            results.append(token)

    return results


def token_set(text: Any) -> Set[str]:
    return set(tokenize(text))


def overlap_score(query_tokens: Set[str], field_text: Any) -> float:
    if not query_tokens:
        return 0.0

    field_tokens = token_set(field_text)

    if not field_tokens:
        return 0.0

    overlap = query_tokens & field_tokens

    return len(overlap) / len(query_tokens)


def exact_phrase_bonus(query: str, field_text: Any) -> float:
    q = normalize_text(query)
    f = normalize_text(field_text)

    if not q or not f:
        return 0.0

    if q in f:
        return 1.0

    return 0.0


def compute_ranking_features(
    query: str,
    candidate: Dict[str, Any],
) -> Dict[str, float]:
    """
    candidate 格式来自 QdrantTool.search:
    {
        "id": ...,
        "score": vector_score,
        "payload": {...}
    }
    """

    payload = candidate.get("payload", {})

    query_tokens = token_set(query)

    title = payload.get("product_title", "")
    description = payload.get("product_description", "")
    bullet = payload.get("product_bullet_point", "")
    brand = payload.get("product_brand", "")
    color = payload.get("product_color", "")
    product_text = payload.get("product_text", "")

    vector_score = float(candidate.get("score", 0.0))

    title_overlap = overlap_score(query_tokens, title)
    bullet_overlap = overlap_score(query_tokens, bullet)
    description_overlap = overlap_score(query_tokens, description)
    brand_overlap = overlap_score(query_tokens, brand)
    color_overlap = overlap_score(query_tokens, color)
    product_text_overlap = overlap_score(query_tokens, product_text)

    title_phrase_bonus = exact_phrase_bonus(query, title)
    product_text_phrase_bonus = exact_phrase_bonus(query, product_text)

    query_coverage = product_text_overlap

    return {
        "vector_score": vector_score,
        "title_overlap": title_overlap,
        "bullet_overlap": bullet_overlap,
        "description_overlap": description_overlap,
        "brand_overlap": brand_overlap,
        "color_overlap": color_overlap,
        "product_text_overlap": product_text_overlap,
        "title_phrase_bonus": title_phrase_bonus,
        "product_text_phrase_bonus": product_text_phrase_bonus,
        "query_coverage": query_coverage,
    }


def compute_final_score(features: Dict[str, float]) -> float:
    """
    MVP 可解释打分公式。

    设计原则：
    - vector_score 仍然重要，但不完全相信
    - title_overlap 权重最高，因为电商搜索 title 是强字段
    - bullet / description 是补充证据
    - phrase bonus 用于奖励整句强匹配
    """

    return (
        0.35 * features["vector_score"]
        + 0.30 * features["title_overlap"]
        + 0.12 * features["bullet_overlap"]
        + 0.08 * features["description_overlap"]
        + 0.05 * features["product_text_overlap"]
        + 0.05 * features["title_phrase_bonus"]
        + 0.05 * features["product_text_phrase_bonus"]
    )


def rerank_candidates(
    query: str,
    candidates: List[Dict[str, Any]],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    reranked = []

    for candidate in candidates:
        features = compute_ranking_features(query, candidate)
        final_score = compute_final_score(features)

        item = dict(candidate)
        item["ranking_features"] = features
        item["final_score"] = final_score

        reranked.append(item)

    reranked.sort(key=lambda x: x["final_score"], reverse=True)

    return reranked[:top_k]


def explain_ranking(item: Dict[str, Any]) -> Dict[str, Any]:
    payload = item.get("payload", {})
    features = item.get("ranking_features", {})

    return {
        "product_id": payload.get("product_id"),
        "title": payload.get("product_title"),
        "brand": payload.get("product_brand"),
        "vector_score": round(features.get("vector_score", 0.0), 4),
        "title_overlap": round(features.get("title_overlap", 0.0), 4),
        "bullet_overlap": round(features.get("bullet_overlap", 0.0), 4),
        "description_overlap": round(features.get("description_overlap", 0.0), 4),
        "query_coverage": round(features.get("query_coverage", 0.0), 4),
        "final_score": round(item.get("final_score", 0.0), 4),
    }