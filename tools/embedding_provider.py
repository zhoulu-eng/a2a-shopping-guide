from abc import ABC, abstractmethod
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Dict, List, Literal, Optional, Sequence
import os

import numpy as np
from dotenv import load_dotenv
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize


EmbeddingTextType = Literal["query", "document"]


@dataclass
class EmbeddingConfig:
    provider: str
    model: str
    dimension: int
    api_key: Optional[str] = None
    base_url: Optional[str] = None


class EmbeddingProvider(ABC):
    """
    Embedding Provider 抽象基类。

    设计目标：
    1. RetrievalAgent 不直接依赖具体厂商 SDK
    2. 支持 OpenAI / DashScope / LocalHash 三种 embedding 来源
    3. 保证 query embedding 和 document embedding 走同一套接口
    """

    provider_name: str
    model: str
    dimension: int

    @abstractmethod
    def embed_text(
        self,
        text: str,
        text_type: EmbeddingTextType = "document",
    ) -> List[float]:
        pass

    @abstractmethod
    def embed_texts(
        self,
        texts: Sequence[str],
        text_type: EmbeddingTextType = "document",
    ) -> List[List[float]]:
        pass


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """
    OpenAI Embedding Provider。

    默认配置：
    - model = text-embedding-3-small
    - dimension = 1536

    说明：
    1. 使用 OPENAI_API_KEY
    2. OPENAI_BASE_URL 可选，默认走 OpenAI 官方地址
    3. text_type 参数会被保留在接口中，但 OpenAI embedding API 本身不区分 query/document
    """

    MAX_BATCH_SIZE = 100

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        dimension: int = 1536,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.provider_name = "openai"
        self.model = model
        self.dimension = dimension
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL")

        if not self.api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is missing. "
                "Please set OPENAI_API_KEY in your .env file, "
                "or switch EMBEDDING_PROVIDER=local_hash."
            )

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "openai package is not installed. "
                "Please run: python -m pip install openai"
            ) from exc

        client_kwargs: Dict[str, Any] = {
            "api_key": self.api_key,
        }

        if self.base_url:
            client_kwargs["base_url"] = self.base_url

        self.client = OpenAI(**client_kwargs)

    def embed_text(
        self,
        text: str,
        text_type: EmbeddingTextType = "document",
    ) -> List[float]:
        vectors = self.embed_texts([text], text_type=text_type)
        return vectors[0]

    def embed_texts(
        self,
        texts: Sequence[str],
        text_type: EmbeddingTextType = "document",
    ) -> List[List[float]]:
        if not texts:
            return []

        cleaned_texts = [str(t).replace("\n", " ").strip() for t in texts]

        if any(not t for t in cleaned_texts):
            raise ValueError("Embedding input contains empty text.")

        all_vectors: List[List[float]] = []

        for start in range(0, len(cleaned_texts), self.MAX_BATCH_SIZE):
            batch = cleaned_texts[start:start + self.MAX_BATCH_SIZE]

            request_kwargs: Dict[str, Any] = {
                "model": self.model,
                "input": batch,
                "encoding_format": "float",
            }

            # OpenAI text-embedding-3 系列支持指定输出维度。
            # 对其他模型不强行传 dimensions，避免兼容性问题。
            if self.model.startswith("text-embedding-3"):
                request_kwargs["dimensions"] = self.dimension

            try:
                response = self.client.embeddings.create(**request_kwargs)
            except Exception as exc:
                raise RuntimeError(
                    "OpenAI embedding request failed. "
                    f"provider=openai, model={self.model}, "
                    f"dimension={self.dimension}, error={repr(exc)}"
                ) from exc

            response_items = sorted(
                response.data,
                key=lambda item: getattr(item, "index", 0),
            )

            for item in response_items:
                vector = getattr(item, "embedding", None)

                if vector is None:
                    raise RuntimeError("OpenAI response missing embedding vector.")

                if len(vector) != self.dimension:
                    raise RuntimeError(
                        "OpenAI embedding dimension mismatch. "
                        f"Expected {self.dimension}, got {len(vector)}. "
                        "Please check EMBEDDING_DIM and EMBEDDING_MODEL."
                    )

                all_vectors.append([float(x) for x in vector])

        return all_vectors


class DashScopeEmbeddingProvider(EmbeddingProvider):
    """
    DashScope / 阿里云百炼 Embedding Provider。

    默认配置：
    - model = text-embedding-v4
    - dimension = 1024

    注意：
    如果账号没有开通 embedding 权限，可能返回 AccessDenied.Unpurchased。
    这不是代码错误，而是账号权限或计费开通问题。
    """

    VALID_DIMS = {2048, 1536, 1024, 768, 512, 256, 128, 64}
    MAX_BATCH_SIZE = 10

    def __init__(
        self,
        model: str = "text-embedding-v4",
        dimension: int = 1024,
        api_key: Optional[str] = None,
    ):
        if dimension not in self.VALID_DIMS:
            raise ValueError(
                f"Invalid DashScope embedding dimension: {dimension}. "
                f"Valid dimensions are: {sorted(self.VALID_DIMS, reverse=True)}"
            )

        self.provider_name = "dashscope"
        self.model = model
        self.dimension = dimension
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")

        if not self.api_key:
            raise RuntimeError(
                "DASHSCOPE_API_KEY is missing. "
                "Please set DASHSCOPE_API_KEY in your .env file, "
                "or switch EMBEDDING_PROVIDER=local_hash."
            )

        try:
            import dashscope
        except ImportError as exc:
            raise RuntimeError(
                "dashscope package is not installed. "
                "Please run: python -m pip install dashscope"
            ) from exc

        self._dashscope = dashscope
        self._dashscope.api_key = self.api_key

    def embed_text(
        self,
        text: str,
        text_type: EmbeddingTextType = "document",
    ) -> List[float]:
        vectors = self.embed_texts([text], text_type=text_type)
        return vectors[0]

    def embed_texts(
        self,
        texts: Sequence[str],
        text_type: EmbeddingTextType = "document",
    ) -> List[List[float]]:
        if not texts:
            return []

        cleaned_texts = [str(t).replace("\n", " ").strip() for t in texts]

        if any(not t for t in cleaned_texts):
            raise ValueError("Embedding input contains empty text.")

        all_vectors: List[List[float]] = []

        for start in range(0, len(cleaned_texts), self.MAX_BATCH_SIZE):
            batch = cleaned_texts[start:start + self.MAX_BATCH_SIZE]

            try:
                response = self._dashscope.TextEmbedding.call(
                    model=self.model,
                    input=batch,
                    dimension=self.dimension,
                    output_type="dense",
                    text_type=text_type,
                )
            except Exception as exc:
                raise RuntimeError(
                    "DashScope embedding request failed before receiving response. "
                    f"provider=dashscope, model={self.model}, "
                    f"dimension={self.dimension}, error={repr(exc)}"
                ) from exc

            if response.status_code != HTTPStatus.OK:
                raise RuntimeError(
                    "DashScope embedding request failed. "
                    f"status_code={response.status_code}, "
                    f"code={getattr(response, 'code', None)}, "
                    f"message={getattr(response, 'message', None)}"
                )

            output = getattr(response, "output", None)

            if not output or "embeddings" not in output:
                raise RuntimeError(
                    "DashScope response missing output.embeddings. "
                    f"Raw output={output}"
                )

            embeddings = sorted(
                output.get("embeddings", []),
                key=lambda item: item.get("text_index", 0),
            )

            for item in embeddings:
                vector = item.get("embedding")

                if vector is None:
                    raise RuntimeError("DashScope response missing embedding vector.")

                if len(vector) != self.dimension:
                    raise RuntimeError(
                        "DashScope embedding dimension mismatch. "
                        f"Expected {self.dimension}, got {len(vector)}. "
                        "Please check EMBEDDING_DIM and EMBEDDING_MODEL."
                    )

                all_vectors.append([float(x) for x in vector])

        return all_vectors


class LocalHashEmbeddingProvider(EmbeddingProvider):
    """
    无 API Key 开发兜底 Embedding Provider。

    它不是语义 embedding 模型，不具备真正的语义理解能力。
    它使用 sklearn HashingVectorizer 将文本映射成固定维度向量。

    作用：
    1. 没有 API Key 时保证 Retrieval / Ranking 主链路可开发
    2. 作为 lexical-hash baseline
    3. 后续可无缝替换为 OpenAI / DashScope

    注意：
    它只能兜底开发，不适合作为最终项目效果展示的核心 embedding。
    """

    def __init__(
        self,
        model: str = "local-hash",
        dimension: int = 1024,
    ):
        self.provider_name = "local_hash"
        self.model = model
        self.dimension = dimension
        self.vectorizer = HashingVectorizer(
            n_features=dimension,
            alternate_sign=False,
            norm=None,
            lowercase=True,
            analyzer="char_wb",
            ngram_range=(3, 5),
        )

    def embed_text(
        self,
        text: str,
        text_type: EmbeddingTextType = "document",
    ) -> List[float]:
        vectors = self.embed_texts([text], text_type=text_type)
        return vectors[0]

    def embed_texts(
        self,
        texts: Sequence[str],
        text_type: EmbeddingTextType = "document",
    ) -> List[List[float]]:
        if not texts:
            return []

        cleaned_texts = [str(t).replace("\n", " ").strip() for t in texts]

        if any(not t for t in cleaned_texts):
            raise ValueError("Embedding input contains empty text.")

        matrix = self.vectorizer.transform(cleaned_texts)
        matrix = normalize(matrix, norm="l2", axis=1)

        vectors = matrix.toarray().astype(np.float32)

        return [row.tolist() for row in vectors]


def _get_embedding_dimension(provider: str, model: str) -> int:
    """
    从 .env 读取 EMBEDDING_DIM。
    如果没有显式配置，则根据 provider/model 给出合理默认值。
    """

    raw_dim = os.getenv("EMBEDDING_DIM")

    if raw_dim:
        try:
            return int(raw_dim)
        except ValueError as exc:
            raise ValueError(
                f"Invalid EMBEDDING_DIM={raw_dim}. It must be an integer."
            ) from exc

    if provider == "openai":
        if model == "text-embedding-3-small":
            return 1536
        if model == "text-embedding-3-large":
            return 3072
        return 1536

    if provider == "dashscope":
        return 1024

    if provider in {"local_hash", "local-hash", "local"}:
        return 1024

    return 1024


def get_embedding_provider() -> EmbeddingProvider:
    """
    从 .env 读取配置，返回对应的 Embedding Provider。

    支持：
    - EMBEDDING_PROVIDER=openai
    - EMBEDDING_PROVIDER=dashscope
    - EMBEDDING_PROVIDER=local_hash

    相关配置：
    - EMBEDDING_MODEL
    - EMBEDDING_DIM
    - OPENAI_API_KEY
    - OPENAI_BASE_URL
    - DASHSCOPE_API_KEY
    """

    load_dotenv()

    provider = os.getenv("EMBEDDING_PROVIDER", "local_hash").strip().lower()

    if provider == "openai":
        model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small").strip()
        dimension = _get_embedding_dimension(provider, model)

        return OpenAIEmbeddingProvider(
            model=model,
            dimension=dimension,
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
        )

    if provider == "dashscope":
        model = os.getenv("EMBEDDING_MODEL", "text-embedding-v4").strip()
        dimension = _get_embedding_dimension(provider, model)

        return DashScopeEmbeddingProvider(
            model=model,
            dimension=dimension,
            api_key=os.getenv("DASHSCOPE_API_KEY"),
        )

    if provider in {"local_hash", "local-hash", "local"}:
        model = os.getenv("EMBEDDING_MODEL", "local-hash").strip()
        dimension = _get_embedding_dimension("local_hash", model)

        return LocalHashEmbeddingProvider(
            model=model,
            dimension=dimension,
        )

    raise NotImplementedError(
        f"Unsupported embedding provider: {provider}. "
        "Supported providers: openai, dashscope, local_hash."
    )
