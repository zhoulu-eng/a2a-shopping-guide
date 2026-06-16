from __future__ import annotations

import json
from typing import Any, Dict, List

from tools.query_constraint_tool import parse_query_constraints


MANUAL_QUERIES: List[str] = [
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


EXPECTED_CHECKS: Dict[str, Dict[str, Any]] = {
    "waterproof bluetooth shower speaker": {
        "core_product_terms": ["speaker"],
        "required_terms": ["speaker"],
        "attribute_constraints": {
            "bluetooth": True,
            "waterproof": True,
        },
    },
    "lawn mower tire replacement": {
        "core_product_terms": ["tire"],
        "required_terms": ["tire"],
    },
    "running shoes women lightweight": {
        "core_product_terms": ["shoe"],
        "required_terms": ["shoe"],
        "soft_terms": ["running", "women", "lightweight"],
    },
    "bluetooth adapter for pc": {
        "core_product_terms": ["adapter"],
        "required_terms": ["adapter", "bluetooth"],
        "attribute_constraints": {
            "bluetooth": True,
        },
    },
    "iphone 12 phone case": {
        "core_product_terms": ["case"],
        "required_terms": ["iphone", "12", "case"],
        "model_constraints": {
            "brand_family": "iphone",
            "model": "12",
        },
        "forbidden_terms": [
            "iphone 8",
            "iphone 8 plus",
            "iphone 11",
            "iphone 7 plus",
        ],
    },
    "coffee grinder electric": {
        "core_product_terms": ["grinder"],
        "required_terms": ["coffee", "grinder"],
        "attribute_constraints": {
            "electric": True,
        },
        "forbidden_terms": [
            "coffee maker",
            "coffeemaker",
            "espresso machine",
        ],
    },
    "dog chew toys aggressive chewers": {
        "core_product_terms": ["dog", "chew", "toy"],
        "required_terms": ["dog"],
        "soft_terms": ["chew", "toy", "aggressive", "chewer"],
        "forbidden_terms": [
            "baby",
            "infant",
            "teether",
            "teething",
            "necklace",
            "fidget",
        ],
    },
    "wireless mouse laptop": {
        "core_product_terms": ["mouse"],
        "required_terms": ["mouse"],
        "attribute_constraints": {
            "wireless": True,
        },
        "forbidden_terms": ["wired", "corded"],
    },
    "yoga mat non slip thick": {
        "core_product_terms": ["yoga", "mat"],
        "required_terms": ["yoga", "mat"],
        "attribute_constraints": {
            "non_slip": True,
            "thick": True,
        },
        "forbidden_terms": [
            "dog mat",
            "car mat",
            "floor mat",
            "bath mat",
            "placemat",
            "baby water mat",
        ],
    },
    "kids backpack school": {
        "core_product_terms": ["backpack"],
        "required_terms": ["backpack"],
        "soft_terms": ["kids", "school"],
        "forbidden_terms": [
            "snack",
            "shoe",
            "book",
            "toy",
            "kindle",
        ],
    },
}


def assert_list_contains(
    actual: List[str],
    expected_items: List[str],
    field_name: str,
    query: str,
) -> List[str]:
    errors: List[str] = []

    actual_set = set(actual or [])

    for item in expected_items:
        if item not in actual_set:
            errors.append(
                f"{query} | {field_name} 缺少: {item} | actual={actual}"
            )

    return errors


def assert_dict_contains(
    actual: Dict[str, Any],
    expected_items: Dict[str, Any],
    field_name: str,
    query: str,
) -> List[str]:
    errors: List[str] = []

    actual = actual or {}

    for key, expected_value in expected_items.items():
        actual_value = actual.get(key)

        if actual_value != expected_value:
            errors.append(
                f"{query} | {field_name}.{key} 期望 {expected_value}, 实际 {actual_value}"
            )

    return errors


def validate_constraints(
    query: str,
    constraints: Dict[str, Any],
) -> List[str]:
    errors: List[str] = []

    expected = EXPECTED_CHECKS.get(query, {})

    errors.extend(
        assert_list_contains(
            actual=constraints.get("core_product_terms") or [],
            expected_items=expected.get("core_product_terms") or [],
            field_name="core_product_terms",
            query=query,
        )
    )

    errors.extend(
        assert_list_contains(
            actual=constraints.get("required_terms") or [],
            expected_items=expected.get("required_terms") or [],
            field_name="required_terms",
            query=query,
        )
    )

    errors.extend(
        assert_list_contains(
            actual=constraints.get("forbidden_terms") or [],
            expected_items=expected.get("forbidden_terms") or [],
            field_name="forbidden_terms",
            query=query,
        )
    )

    errors.extend(
        assert_list_contains(
            actual=constraints.get("soft_terms") or [],
            expected_items=expected.get("soft_terms") or [],
            field_name="soft_terms",
            query=query,
        )
    )

    errors.extend(
        assert_dict_contains(
            actual=constraints.get("model_constraints") or {},
            expected_items=expected.get("model_constraints") or {},
            field_name="model_constraints",
            query=query,
        )
    )

    errors.extend(
        assert_dict_contains(
            actual=constraints.get("attribute_constraints") or {},
            expected_items=expected.get("attribute_constraints") or {},
            field_name="attribute_constraints",
            query=query,
        )
    )

    if not constraints.get("notes"):
        errors.append(f"{query} | notes 为空，不利于调试")

    return errors


def main() -> int:
    print("====== Test Query Constraint Tool ======")

    all_errors: List[str] = []

    for query in MANUAL_QUERIES:
        constraints = parse_query_constraints(query)
        errors = validate_constraints(query, constraints)

        print("=" * 120)
        print(f"QUERY: {query}")
        print(json.dumps(constraints, ensure_ascii=False, indent=2))

        if errors:
            print("[Check] failed")
            for error in errors:
                print(f"  - {error}")
            all_errors.extend(errors)
        else:
            print("[Check] passed")

    print("=" * 120)

    if all_errors:
        print("[Result] status=failed")
        print(f"[Result] failed_count={len(all_errors)}")
        return 1

    print("[Result] status=success")
    print("====== Test Query Constraint Tool Passed ======")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
