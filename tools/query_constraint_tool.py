from __future__ import annotations

import json
import re
from typing import Any, Dict, List


def _normalize_text(text: Any) -> str:
    if text is None:
        return ""

    text = str(text).lower()
    text = text.replace("-", " ")
    text = text.replace("_", " ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokens(text: str) -> List[str]:
    normalized = _normalize_text(text)
    if not normalized:
        return []
    return normalized.split()


def _has_word(text: str, word: str) -> bool:
    normalized = _normalize_text(text)
    target = _normalize_text(word)

    if not target:
        return False

    return re.search(rf"\b{re.escape(target)}\b", normalized) is not None


def _has_phrase(text: str, phrase: str) -> bool:
    normalized = _normalize_text(text)
    target = _normalize_text(phrase)

    if not target:
        return False

    return re.search(rf"\b{re.escape(target)}\b", normalized) is not None


def _unique_keep_order(values: List[str]) -> List[str]:
    seen = set()
    result = []

    for value in values:
        value = _normalize_text(value)
        if not value:
            continue

        if value not in seen:
            seen.add(value)
            result.append(value)

    return result


def _detect_iphone_model(query: str) -> Dict[str, str]:
    normalized = _normalize_text(query)

    match = re.search(
        r"\biphone\s*(\d{1,2})(?:\s*(plus|pro|max|mini))?\b",
        normalized,
    )

    if not match:
        return {}

    model_number = match.group(1)
    model_suffix = match.group(2)

    model = model_number
    if model_suffix:
        model = f"{model_number} {model_suffix}"

    return {
        "brand_family": "iphone",
        "model": model,
    }


def parse_query_constraints(query: str) -> Dict[str, Any]:
    """
    规则型 Query 约束解析。

    当前阶段目标：
    1. 不接 LLM。
    2. 不训练模型。
    3. 不改主链路。
    4. 只为人工诊断 query 建立可解释、可调试的约束结构。

    返回字段：
    - core_product_terms：核心品类词
    - required_terms：硬性必需词
    - forbidden_terms：明显不应该出现的词或短语
    - model_constraints：型号约束，例如 iphone 12
    - attribute_constraints：属性约束，例如 wireless、electric、non_slip
    - soft_terms：弱偏好词，不作为强过滤依据
    - notes：解析说明，方便调试
    """
    normalized = _normalize_text(query)
    token_set = set(_tokens(query))

    constraints: Dict[str, Any] = {
        "query": query,
        "core_product_terms": [],
        "required_terms": [],
        "forbidden_terms": [],
        "model_constraints": {},
        "attribute_constraints": {},
        "soft_terms": [],
        "notes": [],
    }

    # 1. iphone 12 phone case
    if _has_word(normalized, "iphone") and _has_word(normalized, "case"):
        iphone_model = _detect_iphone_model(normalized)

        constraints["core_product_terms"] = ["case"]
        constraints["required_terms"] = ["iphone", "case"]

        if iphone_model:
            constraints["model_constraints"] = iphone_model
            model = iphone_model.get("model", "")
            if model:
                constraints["required_terms"].append(model)

        if iphone_model.get("model") == "12":
            constraints["forbidden_terms"] = [
                "iphone 8",
                "iphone 8 plus",
                "iphone 11",
                "iphone 7 plus",
            ]

        constraints["notes"].append("matched_rule: iphone_model_phone_case")
        constraints["required_terms"] = _unique_keep_order(constraints["required_terms"])
        return constraints

    # 2. wireless mouse laptop
    if _has_word(normalized, "mouse"):
        constraints["core_product_terms"] = ["mouse"]
        constraints["required_terms"] = ["mouse"]

        if _has_word(normalized, "wireless") or _has_word(normalized, "cordless"):
            constraints["attribute_constraints"]["wireless"] = True
            constraints["forbidden_terms"].extend(["wired", "corded"])

        if _has_word(normalized, "laptop"):
            constraints["soft_terms"].append("laptop")

        constraints["notes"].append("matched_rule: mouse_with_optional_wireless")
        constraints["forbidden_terms"] = _unique_keep_order(constraints["forbidden_terms"])
        constraints["soft_terms"] = _unique_keep_order(constraints["soft_terms"])
        return constraints

    # 3. coffee grinder electric
    if _has_word(normalized, "coffee") and _has_word(normalized, "grinder"):
        constraints["core_product_terms"] = ["grinder"]
        constraints["required_terms"] = ["coffee", "grinder"]

        if _has_word(normalized, "electric"):
            constraints["attribute_constraints"]["electric"] = True

        constraints["forbidden_terms"] = [
            "coffee maker",
            "coffeemaker",
            "espresso machine",
        ]
        constraints["notes"].append("matched_rule: coffee_grinder")
        return constraints

    # 4. dog chew toys aggressive chewers
    if _has_word(normalized, "dog") and (
        _has_word(normalized, "chew")
        or _has_word(normalized, "chews")
        or _has_word(normalized, "chewer")
        or _has_word(normalized, "chewers")
    ):
        constraints["core_product_terms"] = ["dog", "chew", "toy"]
        constraints["required_terms"] = ["dog"]
        constraints["soft_terms"] = ["chew", "toy", "aggressive", "chewer"]
        constraints["forbidden_terms"] = [
            "baby",
            "infant",
            "teether",
            "teething",
            "necklace",
            "fidget",
        ]
        constraints["notes"].append("matched_rule: dog_chew_toy")
        return constraints

    # 5. yoga mat non slip thick
    if _has_word(normalized, "yoga") and _has_word(normalized, "mat"):
        constraints["core_product_terms"] = ["yoga", "mat"]
        constraints["required_terms"] = ["yoga", "mat"]

        if (
            _has_phrase(normalized, "non slip")
            or _has_phrase(normalized, "non-slip")
            or _has_word(normalized, "nonslip")
        ):
            constraints["attribute_constraints"]["non_slip"] = True

        if _has_word(normalized, "thick"):
            constraints["attribute_constraints"]["thick"] = True

        constraints["forbidden_terms"] = [
            "dog mat",
            "car mat",
            "floor mat",
            "bath mat",
            "placemat",
            "baby water mat",
        ]
        constraints["notes"].append("matched_rule: yoga_mat")
        return constraints

    # 6. kids backpack school
    if _has_word(normalized, "backpack"):
        constraints["core_product_terms"] = ["backpack"]
        constraints["required_terms"] = ["backpack"]

        if _has_word(normalized, "kids") or _has_word(normalized, "kid"):
            constraints["soft_terms"].append("kids")

        if _has_word(normalized, "school"):
            constraints["soft_terms"].append("school")

        constraints["forbidden_terms"] = [
            "snack",
            "shoe",
            "book",
            "toy",
            "kindle",
        ]
        constraints["notes"].append("matched_rule: backpack")
        constraints["soft_terms"] = _unique_keep_order(constraints["soft_terms"])
        return constraints

    # 7. waterproof bluetooth shower speaker
    if _has_word(normalized, "speaker"):
        constraints["core_product_terms"] = ["speaker"]
        constraints["required_terms"] = ["speaker"]

        if _has_word(normalized, "bluetooth"):
            constraints["attribute_constraints"]["bluetooth"] = True
            constraints["soft_terms"].append("bluetooth")

        if _has_word(normalized, "waterproof"):
            constraints["attribute_constraints"]["waterproof"] = True
            constraints["soft_terms"].append("waterproof")

        if _has_word(normalized, "shower"):
            constraints["soft_terms"].append("shower")

        constraints["notes"].append("matched_rule: speaker")
        constraints["soft_terms"] = _unique_keep_order(constraints["soft_terms"])
        return constraints

    # 8. lawn mower tire replacement
    if _has_word(normalized, "tire") and (
        _has_word(normalized, "mower") or _has_word(normalized, "lawn")
    ):
        constraints["core_product_terms"] = ["tire"]
        constraints["required_terms"] = ["tire"]
        constraints["soft_terms"] = ["lawn", "mower", "replacement"]
        constraints["forbidden_terms"] = [
            "tire spoon",
            "tire iron",
            "tire changing tool",
            "motorcycle",
            "dirt bike",
        ]
        constraints["notes"].append("matched_rule: lawn_mower_tire")
        return constraints

    # 9. running shoes women lightweight
    if (
        _has_word(normalized, "shoe")
        or _has_word(normalized, "shoes")
        or _has_word(normalized, "sneaker")
        or _has_word(normalized, "sneakers")
    ):
        constraints["core_product_terms"] = ["shoe"]
        constraints["required_terms"] = ["shoe"]
        constraints["soft_terms"] = []

        for term in ["running", "women", "lightweight"]:
            if _has_word(normalized, term):
                constraints["soft_terms"].append(term)

        constraints["notes"].append("matched_rule: shoes")
        constraints["soft_terms"] = _unique_keep_order(constraints["soft_terms"])
        return constraints

    # 10. bluetooth adapter for pc
    if _has_word(normalized, "adapter"):
        constraints["core_product_terms"] = ["adapter"]
        constraints["required_terms"] = ["adapter"]

        if _has_word(normalized, "bluetooth"):
            constraints["required_terms"].append("bluetooth")
            constraints["attribute_constraints"]["bluetooth"] = True

        if _has_word(normalized, "pc"):
            constraints["soft_terms"].append("pc")

        constraints["notes"].append("matched_rule: adapter")
        constraints["required_terms"] = _unique_keep_order(constraints["required_terms"])
        constraints["soft_terms"] = _unique_keep_order(constraints["soft_terms"])
        return constraints

    # 默认兜底：不强行猜约束，避免误伤。
    constraints["notes"].append("matched_rule: fallback_no_strong_constraints")
    constraints["soft_terms"] = sorted(token_set)

    return constraints


def _run_self_test() -> int:
    queries = [
        "waterproof bluetooth shower speaker",
        "lawn mower tire replacement",
        "running shoes women lightweight",
        "bluetooth adapter for pc",
        "iphone 12 phone case",
        "coffee grinder electric",
        "dog chew toys aggressive chewers",
        "wireless mouse laptop",
        "yoga mat non slip thick",
        "kids backpack school",
    ]

    print("====== QueryConstraintTool Self Test ======")

    failed = 0

    for query in queries:
        constraints = parse_query_constraints(query)

        print("-" * 100)
        print(f"QUERY: {query}")
        print(json.dumps(constraints, ensure_ascii=False, indent=2))

        core_terms = constraints.get("core_product_terms") or []
        required_terms = constraints.get("required_terms") or []
        notes = constraints.get("notes") or []

        if not core_terms:
            print(f"[FAIL] core_product_terms is empty: {query}")
            failed += 1

        if not required_terms:
            print(f"[FAIL] required_terms is empty: {query}")
            failed += 1

        if not notes:
            print(f"[FAIL] notes is empty: {query}")
            failed += 1

    print("-" * 100)

    iphone_constraints = parse_query_constraints("iphone 12 phone case")
    if iphone_constraints["model_constraints"].get("model") != "12":
        print("[FAIL] iphone 12 model constraint not detected")
        failed += 1

    mouse_constraints = parse_query_constraints("wireless mouse laptop")
    if mouse_constraints["attribute_constraints"].get("wireless") is not True:
        print("[FAIL] wireless mouse attribute not detected")
        failed += 1

    grinder_constraints = parse_query_constraints("coffee grinder electric")
    if grinder_constraints["attribute_constraints"].get("electric") is not True:
        print("[FAIL] electric grinder attribute not detected")
        failed += 1

    yoga_constraints = parse_query_constraints("yoga mat non slip thick")
    if yoga_constraints["attribute_constraints"].get("non_slip") is not True:
        print("[FAIL] yoga mat non_slip attribute not detected")
        failed += 1

    if failed > 0:
        print(f"[Result] status=failed, failed_count={failed}")
        return 1

    print("[Result] status=success")
    print("====== QueryConstraintTool Self Test Passed ======")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_self_test())
