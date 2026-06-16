from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple

from tools.query_constraint_tool import parse_query_constraints


SearchResult = Dict[str, Any]


TEXT_FIELDS_FOR_FULL_CHECK = [
    "product_title",
    "product_brand",
    "product_color",
    "product_bullet_point",
    "product_description",
    "product_text",
]

TEXT_FIELDS_FOR_COMPACT_CHECK = [
    "product_title",
    "product_brand",
    "product_color",
    "product_bullet_point",
]


TERM_ALIASES: Dict[str, List[str]] = {
    "adapter": ["adapter", "adapters", "dongle", "dongles"],
    "backpack": ["backpack", "backpacks", "bookbag", "bookbags", "schoolbag", "schoolbags"],
    "book": ["book", "books", "notebook", "notebooks"],
    "case": ["case", "cases", "cover", "covers"],
    "chew": ["chew", "chews", "chewing"],
    "chewer": ["chewer", "chewers"],
    "dog": ["dog", "dogs"],
    "grinder": ["grinder", "grinders"],
    "iphone": ["iphone"],
    "mat": ["mat", "mats"],
    "mouse": ["mouse", "mice"],
    "shoe": ["shoe", "shoes", "sneaker", "sneakers"],
    "snack": ["snack", "snacks"],
    "speaker": ["speaker", "speakers"],
    "tire": ["tire", "tires", "tyre", "tyres"],
    "toy": ["toy", "toys"],
}


def clean_text(value: Any) -> str:
    if value is None:
        return ""

    text = str(value).strip()

    if not text:
        return ""

    if text.lower() in {"nan", "none", "null"}:
        return ""

    return " ".join(text.split())


def normalize_text(value: Any) -> str:
    text = clean_text(value).lower()
    text = text.replace("-", " ")
    text = text.replace("_", " ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_payload(candidate: SearchResult) -> Dict[str, Any]:
    payload = candidate.get("payload") or {}
    if isinstance(payload, dict):
        return payload
    return {}


def get_payload_text(payload: Dict[str, Any], fields: List[str]) -> str:
    parts: List[str] = []

    for field in fields:
        value = clean_text(payload.get(field))
        if value:
            parts.append(value)

    return " ".join(parts)


def get_title_text(candidate: SearchResult) -> str:
    payload = get_payload(candidate)
    return clean_text(payload.get("product_title") or payload.get("title"))


def get_compact_text(candidate: SearchResult) -> str:
    payload = get_payload(candidate)
    return get_payload_text(payload, TEXT_FIELDS_FOR_COMPACT_CHECK)


def get_full_text(candidate: SearchResult) -> str:
    payload = get_payload(candidate)
    return get_payload_text(payload, TEXT_FIELDS_FOR_FULL_CHECK)


def has_word(text: str, word: str) -> bool:
    normalized = normalize_text(text)
    target = normalize_text(word)

    if not target:
        return False

    return re.search(rf"\b{re.escape(target)}\b", normalized) is not None


def has_phrase(text: str, phrase: str) -> bool:
    normalized = normalize_text(text)
    target = normalize_text(phrase)

    if not target:
        return False

    return re.search(rf"\b{re.escape(target)}\b", normalized) is not None


def term_present(text: str, term: str) -> bool:
    normalized_term = normalize_text(term)

    if not normalized_term:
        return False

    if " " in normalized_term:
        return has_phrase(text, normalized_term)

    aliases = TERM_ALIASES.get(normalized_term, [normalized_term])

    for alias in aliases:
        if has_word(text, alias):
            return True

    return False


def term_present_in_any_text(term: str, *texts: str) -> bool:
    for text in texts:
        if term_present(text, term):
            return True

    return False


def any_term_present(text: str, terms: List[str]) -> bool:
    for term in terms:
        if term_present(text, term):
            return True

    return False


def any_phrase_present(text: str, phrases: List[str]) -> bool:
    for phrase in phrases:
        if has_phrase(text, phrase):
            return True

    return False


def forbidden_term_hit(term: str, title_text: str, compact_text: str) -> bool:
    """
    forbidden_terms 检查原则：

    1. 短语类 forbidden term：查 title + brand + color + bullet。
    2. 单词类 forbidden term：优先查标题。
    3. 单词类支持简单复数别名，例如 snack -> snacks。
    4. 不查超长 product_text，避免因为描述噪声误杀。
    """
    normalized_term = normalize_text(term)

    if not normalized_term:
        return False

    if " " in normalized_term:
        return has_phrase(compact_text, normalized_term)

    aliases = TERM_ALIASES.get(normalized_term, [normalized_term])

    for alias in aliases:
        if has_word(title_text, alias):
            return True

    return False


def check_required_terms(
    constraints: Dict[str, Any],
    title_text: str,
    compact_text: str,
) -> List[str]:
    """
    必需词检查。

    不使用 description / product_text 兜底。
    原因：长文本噪声太大，容易把零食、电脑、玩具误判为目标商品。
    """
    reasons: List[str] = []

    required_terms = constraints.get("required_terms") or []

    for term in required_terms:
        if not term_present_in_any_text(term, title_text, compact_text):
            reasons.append(f"missing_required_term:{term}")

    return reasons


def title_has_backpack_product(title_text: str) -> bool:
    return any_term_present(
        title_text,
        ["backpack", "bookbag", "schoolbag"],
    )


def should_skip_general_forbidden_terms(query: str, title_text: str) -> bool:
    """
    对 kids backpack school 做特殊保护：

    如果标题明确是背包类商品，就不要用通用 forbidden_terms 误杀。
    原因：
    - backpack 标题里常出现 bookbag。
    - backpack bullet 里常出现 water bottle pocket、books、school supplies。
    - 这些不是错品信号。
    后续由 query-specific 规则过滤真正的 backpack accessory / keychain / zipper pull。
    """
    normalized_query = normalize_text(query)

    if normalized_query == "kids backpack school" and title_has_backpack_product(title_text):
        return True

    return False


def check_forbidden_terms(
    constraints: Dict[str, Any],
    title_text: str,
    compact_text: str,
) -> List[str]:
    reasons: List[str] = []

    forbidden_terms = constraints.get("forbidden_terms") or []

    for term in forbidden_terms:
        if forbidden_term_hit(term, title_text=title_text, compact_text=compact_text):
            reasons.append(f"hit_forbidden_term:{term}")

    return reasons


def check_iphone_model_rules(
    constraints: Dict[str, Any],
    title_text: str,
    compact_text: str,
) -> List[str]:
    reasons: List[str] = []

    model_constraints = constraints.get("model_constraints") or {}

    if model_constraints.get("brand_family") != "iphone":
        return reasons

    expected_model = normalize_text(model_constraints.get("model"))

    if not expected_model:
        return reasons

    if expected_model == "12":
        bad_models = [
            "iphone 8 plus",
            "iphone 8",
            "iphone 11",
            "iphone 7 plus",
        ]

        for bad_model in bad_models:
            if has_phrase(compact_text, bad_model):
                reasons.append(f"iphone_model_mismatch:{bad_model}")

        if term_present_in_any_text("iphone", title_text, compact_text):
            if not has_phrase(compact_text, "iphone 12"):
                reasons.append("iphone_model_missing:iphone 12")

    return reasons


def check_attribute_rules(
    constraints: Dict[str, Any],
    title_text: str,
    compact_text: str,
) -> List[str]:
    reasons: List[str] = []

    attrs = constraints.get("attribute_constraints") or {}

    if attrs.get("wireless") is True:
        if has_word(title_text, "wired") or has_word(compact_text, "wired"):
            reasons.append("attribute_conflict:wireless_query_but_wired_candidate")

        if has_word(title_text, "corded") or has_word(compact_text, "corded"):
            reasons.append("attribute_conflict:wireless_query_but_corded_candidate")

    return reasons


def is_wireless_signal(text: str) -> bool:
    wireless_terms = [
        "wireless",
        "cordless",
        "bluetooth",
        "2 4g",
        "2 4 ghz",
        "2 4ghz",
    ]

    normalized = normalize_text(text)

    for term in wireless_terms:
        if has_phrase(normalized, term):
            return True

    return False


def title_has_mouse_device(title_text: str) -> bool:
    if not term_present(title_text, "mouse"):
        return False

    character_mouse_phrases = [
        "mickey mouse",
        "minnie mouse",
        "disney mouse",
    ]

    if any_phrase_present(title_text, character_mouse_phrases):
        return False

    return True


def check_query_specific_rules(
    query: str,
    constraints: Dict[str, Any],
    title_text: str,
    compact_text: str,
    full_text: str,
) -> List[str]:
    reasons: List[str] = []
    normalized_query = normalize_text(query)

    if normalized_query == "coffee grinder electric":
        has_grinder = term_present_in_any_text("grinder", title_text, compact_text)

        if (
            has_phrase(compact_text, "coffee maker")
            or has_word(compact_text, "coffeemaker")
            or has_phrase(compact_text, "espresso machine")
        ) and not has_grinder:
            reasons.append("category_mismatch:coffee_maker_without_grinder")

    if normalized_query == "dog chew toys aggressive chewers":
        has_dog = term_present_in_any_text("dog", title_text, compact_text)
        has_chew_or_toy = any_term_present(
            compact_text,
            ["chew", "chewer", "toy"],
        )

        bad_dog_product_phrases = [
            "dog pool",
            "pet pool",
            "dog mat",
            "dog pen mat",
            "puppy pad",
            "pee pad",
            "dog bath",
        ]

        for phrase in bad_dog_product_phrases:
            if has_phrase(compact_text, phrase):
                reasons.append(f"category_mismatch:dog_product_but_not_chew_toy:{phrase}")

        if has_dog and not has_chew_or_toy:
            reasons.append("category_mismatch:dog_product_but_not_chew_toy")

        bad_terms = ["baby", "infant", "teether", "teething", "necklace", "fidget"]

        for term in bad_terms:
            if forbidden_term_hit(term, title_text=title_text, compact_text=compact_text):
                reasons.append(f"category_mismatch:not_dog_chew_toy:{term}")

    if normalized_query == "wireless mouse laptop":
        has_mouse_device = title_has_mouse_device(title_text)
        has_wireless = is_wireless_signal(title_text) or is_wireless_signal(compact_text)

        bad_device_phrases = [
            "wireless headphones",
            "wireless headset",
            "bluetooth adapter",
            "hdmi adapter",
            "hdmi display dongle",
            "display dongle",
            "desktop pc",
            "laptop computer",
            "computer intel",
            "building kit",
            "lego art",
            "mickey mouse",
            "gaming keyboard mouse combo",
            "keyboard mouse combo",
        ]

        for phrase in bad_device_phrases:
            if has_phrase(compact_text, phrase):
                reasons.append(f"category_mismatch:{phrase}")

        if not has_mouse_device:
            reasons.append("category_mismatch:not_mouse_device")

        if has_mouse_device and not has_wireless:
            reasons.append("missing_attribute:wireless")

    if normalized_query == "yoga mat non slip thick":
        bad_mat_phrases = [
            "dog mat",
            "car mat",
            "floor mat",
            "bath mat",
            "placemat",
            "baby water mat",
        ]

        for phrase in bad_mat_phrases:
            if has_phrase(compact_text, phrase):
                reasons.append(f"category_mismatch:{phrase}")

    if normalized_query == "kids backpack school":
        has_backpack_in_title = title_has_backpack_product(title_text)

        if not has_backpack_in_title:
            reasons.append("category_mismatch:not_backpack_title")

            bad_terms = ["snack", "shoe", "book", "toy", "kindle"]

            for term in bad_terms:
                if forbidden_term_hit(term, title_text=title_text, compact_text=compact_text):
                    reasons.append(f"category_mismatch:not_backpack:{term}")

            bad_product_phrases = [
                "water bottle",
                "lunch box",
                "lunch snack",
                "potato crisps",
                "fruit on the go",
                "mechanical pencil",
                "ballpoint pen",
            ]

            for phrase in bad_product_phrases:
                if has_phrase(compact_text, phrase):
                    reasons.append(f"category_mismatch:not_backpack:{phrase}")

        else:
            # 标题里有 backpack/bookbag/schoolbag，并不代表一定是背包。
            # 还要过滤“挂在背包上的小配件”“拉链替换件”“fidget toy for backpack”等。
            bad_backpack_accessory_phrases = [
                "keychain",
                "key ring",
                "keyring",
                "zipper pull",
                "zipper tab",
                "zipper extender",
                "replacement metal handle",
                "attaches to keys backpack",
                "fidget toy",
                "fidget toys",
                "squeeze a bean",
                "bubble pop",
            ]

            for phrase in bad_backpack_accessory_phrases:
                if has_phrase(compact_text, phrase):
                    reasons.append(f"category_mismatch:backpack_accessory:{phrase}")

    if normalized_query == "bluetooth adapter for pc":
        bad_adapter_phrases = [
            "car charger",
            "fm transmitter",
            "marine gauge receiver",
        ]

        for phrase in bad_adapter_phrases:
            if has_phrase(compact_text, phrase):
                reasons.append(f"category_mismatch:not_pc_bluetooth_adapter:{phrase}")

    return reasons


def dedupe_reasons(reasons: List[str]) -> List[str]:
    seen = set()
    result: List[str] = []

    for reason in reasons:
        if reason not in seen:
            seen.add(reason)
            result.append(reason)

    return result


def check_candidate_against_constraints(
    query: str,
    candidate: SearchResult,
    constraints: Dict[str, Any],
) -> Dict[str, Any]:
    """
    检查单个候选商品是否满足 Query 约束。

    返回：
    {
      "keep": bool,
      "filter_reasons": [...]
    }
    """
    title_text = get_title_text(candidate)
    compact_text = get_compact_text(candidate)
    full_text = get_full_text(candidate)

    reasons: List[str] = []

    reasons.extend(
        check_required_terms(
            constraints=constraints,
            title_text=title_text,
            compact_text=compact_text,
        )
    )

    if not should_skip_general_forbidden_terms(query=query, title_text=title_text):
        reasons.extend(
            check_forbidden_terms(
                constraints=constraints,
                title_text=title_text,
                compact_text=compact_text,
            )
        )

    reasons.extend(
        check_iphone_model_rules(
            constraints=constraints,
            title_text=title_text,
            compact_text=compact_text,
        )
    )

    reasons.extend(
        check_attribute_rules(
            constraints=constraints,
            title_text=title_text,
            compact_text=compact_text,
        )
    )

    reasons.extend(
        check_query_specific_rules(
            query=query,
            constraints=constraints,
            title_text=title_text,
            compact_text=compact_text,
            full_text=full_text,
        )
    )

    reasons = dedupe_reasons(reasons)

    return {
        "keep": len(reasons) == 0,
        "filter_reasons": reasons,
    }


def filtered_display_item(
    candidate: SearchResult,
    filter_reasons: List[str],
) -> Dict[str, Any]:
    payload = get_payload(candidate)

    return {
        "id": candidate.get("id"),
        "score": candidate.get("score"),
        "product_id": clean_text(payload.get("product_id")),
        "product_title": clean_text(payload.get("product_title") or payload.get("title")),
        "filter_reasons": filter_reasons,
    }


def add_filter_debug(
    candidate: SearchResult,
    keep: bool,
    filter_reasons: List[str],
) -> SearchResult:
    item = dict(candidate)
    item["filter_debug"] = {
        "keep": keep,
        "filter_reasons": list(filter_reasons),
    }
    return item


def filter_candidates(
    query: str,
    candidates: List[SearchResult],
    top_k: int = 5,
    mode: str = "hard",
) -> Dict[str, Any]:
    """
    对召回候选做硬过滤。

    注意：
    - 当前只支持 mode="hard"。
    - 不补齐错误商品；过滤后不足 top_k 就返回已有 kept。
    - 不改变主链路，只服务独立实验脚本。
    """
    if mode != "hard":
        raise ValueError("Only mode='hard' is supported in current stage.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")

    candidates = candidates or []
    constraints = parse_query_constraints(query)

    kept: List[SearchResult] = []
    filtered: List[Dict[str, Any]] = []

    for candidate in candidates:
        check_result = check_candidate_against_constraints(
            query=query,
            candidate=candidate,
            constraints=constraints,
        )

        keep = bool(check_result.get("keep"))
        filter_reasons = check_result.get("filter_reasons") or []

        if keep:
            if len(kept) < top_k:
                kept.append(
                    add_filter_debug(
                        candidate=candidate,
                        keep=True,
                        filter_reasons=[],
                    )
                )
        else:
            filtered.append(
                filtered_display_item(
                    candidate=candidate,
                    filter_reasons=filter_reasons,
                )
            )

    return {
        "query": query,
        "constraints": constraints,
        "kept": kept,
        "filtered": filtered,
        "summary": {
            "input_count": len(candidates),
            "kept_count": len(kept),
            "filtered_count": len(filtered),
        },
    }


def _make_candidate(
    product_id: str,
    title: str,
    score: float = 1.0,
    bullet: str = "",
    description: str = "",
    product_text: str = "",
) -> SearchResult:
    if not product_text:
        product_text = " ".join([title, bullet, description]).strip()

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
            "product_text": product_text,
        },
    }


def _assert_keep(query: str, candidate: SearchResult) -> Tuple[bool, str]:
    constraints = parse_query_constraints(query)
    result = check_candidate_against_constraints(query, candidate, constraints)
    keep = bool(result["keep"])
    return keep, json.dumps(result, ensure_ascii=False)


def _run_self_test() -> int:
    print("====== PostFilterTool Self Test ======")

    cases = [
        (
            "iphone 12 phone case",
            _make_candidate("good_iphone12", "Clear Case for iPhone 12"),
            True,
        ),
        (
            "iphone 12 phone case",
            _make_candidate("bad_iphone11", "Silicone Case for iPhone 11"),
            False,
        ),
        (
            "wireless mouse laptop",
            _make_candidate("good_wireless_mouse", "2.4G Wireless Mouse for Laptop"),
            True,
        ),
        (
            "wireless mouse laptop",
            _make_candidate("bad_wired_mouse", "USB Wired Mouse for Computer"),
            False,
        ),
        (
            "wireless mouse laptop",
            _make_candidate("bad_non_wireless_mouse", "Logitech G600 MMO Gaming Mouse"),
            False,
        ),
        (
            "wireless mouse laptop",
            _make_candidate(
                "bad_adapter_with_mouse_in_description",
                "Bluetooth Adapter for PC",
                description="Compatible with laptop keyboard and mouse.",
            ),
            False,
        ),
        (
            "wireless mouse laptop",
            _make_candidate("bad_mickey", "LEGO Art Disney Mickey Mouse Building Kit"),
            False,
        ),
        (
            "coffee grinder electric",
            _make_candidate("good_grinder", "Electric Coffee Grinder with Stainless Steel Blades"),
            True,
        ),
        (
            "coffee grinder electric",
            _make_candidate("bad_maker", "Programmable Coffee Maker Machine"),
            False,
        ),
        (
            "dog chew toys aggressive chewers",
            _make_candidate("good_dog_chew", "Dog Chew Toys for Aggressive Chewers"),
            True,
        ),
        (
            "dog chew toys aggressive chewers",
            _make_candidate("bad_baby_teether", "Baby Teether Chew Necklace"),
            False,
        ),
        (
            "dog chew toys aggressive chewers",
            _make_candidate("bad_dog_pool", "Foldable Dog Pet Pool for Summer"),
            False,
        ),
        (
            "dog chew toys aggressive chewers",
            _make_candidate("bad_dog_mat", "Dog Pen Mat Waterproof Puppy Pad"),
            False,
        ),
        (
            "yoga mat non slip thick",
            _make_candidate("good_yoga_mat", "Thick Non Slip Yoga Mat for Exercise"),
            True,
        ),
        (
            "yoga mat non slip thick",
            _make_candidate("bad_dog_mat", "Waterproof Dog Mat for Crate"),
            False,
        ),
        (
            "kids backpack school",
            _make_candidate("good_backpack", "Kids School Backpack for Girls and Boys"),
            True,
        ),
        (
            "kids backpack school",
            _make_candidate("good_bookbag", "School Bookbag Backpack for Kids"),
            True,
        ),
        (
            "kids backpack school",
            _make_candidate(
                "good_real_backpack_with_bullet_noise",
                "Business Travel Backpack, Laptop Backpack for Boys Girls College School Bookbag",
                bullet="Side water bottle pocket. Holds books and school supplies.",
            ),
            True,
        ),
        (
            "kids backpack school",
            _make_candidate("bad_book", "Children Picture Book for School"),
            False,
        ),
        (
            "kids backpack school",
            _make_candidate(
                "bad_snack_with_backpack_in_description",
                "Kids School Lunch Snacks",
                description="Great for lunch boxes and backpacks.",
            ),
            False,
        ),
        (
            "kids backpack school",
            _make_candidate("bad_water_bottle", "Sports Water Bottle for Kids School"),
            False,
        ),
        (
            "kids backpack school",
            _make_candidate("bad_zipper_pull", "10 Pieces Zipper Pull Tab Replacement for Backpack Jacket Handbag"),
            False,
        ),
        (
            "kids backpack school",
            _make_candidate("bad_fidget_keychain", "Fidget Toys Keychain Easily Attaches to Keys Backpack"),
            False,
        ),
        (
            "running shoes women lightweight",
            _make_candidate("good_women_men_shoes", "Running Shoes for Women Men Lightweight Sneakers"),
            True,
        ),
        (
            "bluetooth adapter for pc",
            _make_candidate("good_adapter", "USB Bluetooth Adapter Dongle for PC"),
            True,
        ),
        (
            "bluetooth adapter for pc",
            _make_candidate("bad_car_adapter", "Handsfree Call Car Charger Wireless Bluetooth FM Transmitter Radio Receiver Adapter"),
            False,
        ),
    ]

    failed = 0

    for query, candidate, expected_keep in cases:
        actual_keep, debug_text = _assert_keep(query, candidate)
        title = get_title_text(candidate)

        if actual_keep != expected_keep:
            print("[FAIL]")
            print(f"  query={query}")
            print(f"  title={title}")
            print(f"  expected_keep={expected_keep}")
            print(f"  actual_keep={actual_keep}")
            print(f"  debug={debug_text}")
            failed += 1
        else:
            print(
                f"[OK] query={query} | expected_keep={expected_keep} | title={title}"
            )

    print("-" * 100)

    sample_result = filter_candidates(
        query="kids backpack school",
        candidates=[
            _make_candidate(
                "good_real_backpack",
                "Business Travel Backpack, Laptop Backpack for Boys Girls College School Bookbag",
                score=1.0,
                bullet="Side water bottle pocket. Holds books and school supplies.",
            ),
            _make_candidate("bad_snack", "Kids School Lunch Snacks", score=0.9),
            _make_candidate("bad_zipper", "10 Pieces Zipper Pull Tab Replacement for Backpack Jacket Handbag", score=0.8),
        ],
        top_k=5,
        mode="hard",
    )

    print(json.dumps(sample_result, ensure_ascii=False, indent=2))

    if failed > 0:
        print(f"[Result] status=failed, failed_count={failed}")
        return 1

    print("[Result] status=success")
    print("====== PostFilterTool Self Test Passed ======")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_self_test())
