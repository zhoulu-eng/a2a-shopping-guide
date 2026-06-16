from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
from rank_bm25 import BM25Okapi


ProductLike = Union[Dict[str, Any], Any]


class BM25Tool:
    """
    BM25 商品召回工具。

    当前定位：
    - 只作为独立检索基线
    - 不替换 Qdrant / DashScope 主链路
    - 不做 BM25 + 向量融合
    - 不做复杂 NLP 分词

    返回结构尽量对齐 QdrantTool.search：
    [
        {
            "id": ...,
            "score": ...,
            "payload": {...}
        }
    ]
    """

    INDEX_FILENAME = "bm25_index.pkl"

    TEXT_FIELDS_FALLBACK = [
        "product_title",
        "product_brand",
        "product_color",
        "product_bullet_point",
        "product_description",
    ]

    def __init__(
        self,
        bm25: Optional[BM25Okapi] = None,
        payloads: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.bm25 = bm25
        self.payloads = payloads or []
        self.ids = ids or []
        self.metadata = metadata or {}

    @staticmethod
    def _is_missing(value: Any) -> bool:
        if value is None:
            return True

        try:
            return bool(value != value)
        except Exception:
            return False

    @classmethod
    def _to_clean_str(cls, value: Any) -> str:
        if cls._is_missing(value):
            return ""

        text = str(value).strip()
        if not text or text.lower() == "nan":
            return ""

        return text

    @classmethod
    def tokenize(cls, text: str) -> List[str]:
        """
        简单英文分词。

        设计原则：
        1. 小写化
        2. 保留英文和数字
        3. 尽量保留型号词，例如 iphone、12、8、plus、ipx7、13x5.00-6
        4. 不做复杂词形还原，不引入额外 NLP 依赖
        5. 不做强 stopword 清洗，避免误删商品关键词
        """
        text = cls._to_clean_str(text).lower()

        raw_tokens = re.findall(
            r"[a-z0-9]+(?:[._/-][a-z0-9]+)*",
            text,
        )

        tokens: List[str] = []

        for token in raw_tokens:
            token = token.strip("._/-")
            if not token:
                continue

            if len(token) >= 2 or token.isdigit():
                tokens.append(token)

            # 对型号词额外拆分一份子 token。
            # 例如：
            # 13x5.00-6 -> 13x5, 00, 6
            # wired/wireless -> wired, wireless
            if any(sep in token for sep in [".", "-", "_", "/"]):
                parts = re.split(r"[._/-]+", token)
                for part in parts:
                    part = part.strip()
                    if part and (len(part) >= 2 or part.isdigit()):
                        tokens.append(part)

        return tokens

    @classmethod
    def _build_product_text(cls, product: Dict[str, Any]) -> str:
        product_text = cls._to_clean_str(product.get("product_text"))

        if product_text:
            return product_text

        parts = []
        for field in cls.TEXT_FIELDS_FALLBACK:
            value = cls._to_clean_str(product.get(field))
            if value:
                parts.append(value)

        return " ".join(parts)

    @classmethod
    def _normalize_payload_value(cls, value: Any) -> Any:
        if cls._is_missing(value):
            return None

        if isinstance(value, np.generic):
            return value.item()

        return value

    @classmethod
    def _normalize_product(cls, product: ProductLike) -> Dict[str, Any]:
        if isinstance(product, dict):
            raw = product
        else:
            raw = dict(product)

        return {
            key: cls._normalize_payload_value(value)
            for key, value in raw.items()
        }

    @classmethod
    def build_from_products(
        cls,
        products: Sequence[ProductLike],
    ) -> "BM25Tool":
        """
        从商品数据构建 BM25 索引。

        products 可以是：
        - pandas DataFrame
        - list[dict]
        - 其他可转 dict 的记录序列
        """
        if hasattr(products, "to_dict"):
            records = products.to_dict("records")
        else:
            records = list(products)

        if not records:
            raise ValueError("Cannot build BM25 index from empty products.")

        payloads: List[Dict[str, Any]] = []
        ids: List[Any] = []
        tokenized_corpus: List[List[str]] = []

        for idx, product in enumerate(records):
            payload = cls._normalize_product(product)
            text = cls._build_product_text(payload)
            tokens = cls.tokenize(text)

            payloads.append(payload)

            point_id = payload.get("qdrant_point_id")
            product_id = payload.get("product_id")

            if point_id is not None:
                ids.append(point_id)
            elif product_id is not None:
                ids.append(product_id)
            else:
                ids.append(idx)

            tokenized_corpus.append(tokens)

        bm25 = BM25Okapi(tokenized_corpus)

        metadata = {
            "num_products": len(payloads),
            "index_type": "BM25Okapi",
            "tokenizer": "simple_regex_english_numeric",
            "text_priority": "product_text_then_fallback_fields",
        }

        return cls(
            bm25=bm25,
            payloads=payloads,
            ids=ids,
            metadata=metadata,
        )

    def save(self, index_dir: Union[str, Path]) -> Path:
        if self.bm25 is None:
            raise ValueError("Cannot save BM25 index before build/load.")

        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)

        index_path = index_dir / self.INDEX_FILENAME

        data = {
            "bm25": self.bm25,
            "payloads": self.payloads,
            "ids": self.ids,
            "metadata": self.metadata,
        }

        with index_path.open("wb") as f:
            pickle.dump(data, f)

        return index_path

    @classmethod
    def load(cls, index_dir_or_file: Union[str, Path]) -> "BM25Tool":
        path = Path(index_dir_or_file)

        if path.is_dir():
            path = path / cls.INDEX_FILENAME

        if not path.exists():
            raise FileNotFoundError(f"BM25 index file not found: {path}")

        with path.open("rb") as f:
            data = pickle.load(f)

        return cls(
            bm25=data["bm25"],
            payloads=data["payloads"],
            ids=data["ids"],
            metadata=data.get("metadata", {}),
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        if self.bm25 is None:
            raise ValueError("BM25 index is not loaded or built.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")

        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        if len(scores) == 0:
            return []

        top_k = min(top_k, len(scores))

        ranked_indices = np.argsort(-scores, kind="stable")[:top_k]

        results: List[Dict[str, Any]] = []

        for idx in ranked_indices:
            idx_int = int(idx)

            results.append(
                {
                    "id": self.ids[idx_int],
                    "score": float(scores[idx_int]),
                    "payload": self.payloads[idx_int],
                }
            )

        return results

    def count(self) -> int:
        return len(self.payloads)
