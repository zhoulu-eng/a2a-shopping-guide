from typing import Any, Dict, List, Optional, Sequence, Union
import os

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client import models


PointId = Union[int, str]


class QdrantTool:
    """
    Qdrant 工具封装。

    MVP 默认使用 Qdrant Local Mode：
    - 不需要 Docker
    - 不需要启动本地 Qdrant Server
    - 向量数据持久化到本地 .qdrant 目录

    重要约束：
    - collection_name 必须由调用方显式传入，或通过 .env / 环境变量 QDRANT_COLLECTION 提供。
    - 不允许静默回退到旧的 products_local_hash_1024。
    - 这样可以避免 DashScope 主链路在环境变量缺失时误连旧 LocalHash 索引。
    """

    def __init__(
        self,
        collection_name: Optional[str] = None,
        vector_size: Optional[int] = None,
        qdrant_mode: Optional[str] = None,
        qdrant_path: Optional[str] = None,
        host: Optional[str] = None,
        port: Optional[int] = None,
    ):
        load_dotenv()

        self.collection_name = self._resolve_collection_name(collection_name)

        self.vector_size = vector_size or int(os.getenv("EMBEDDING_DIM", "1024"))

        self.qdrant_mode = (
            qdrant_mode
            or os.getenv("QDRANT_MODE", "local")
        ).lower()

        self.qdrant_path = qdrant_path or os.getenv("QDRANT_PATH", ".qdrant")

        self.host = host or os.getenv("QDRANT_HOST", "localhost")
        self.port = port or int(os.getenv("QDRANT_PORT", "6333"))

        self.client = self._create_client()

    @staticmethod
    def _resolve_collection_name(collection_name: Optional[str]) -> str:
        """
        解析 Qdrant collection 名称。

        优先级：
        1. 初始化 QdrantTool 时显式传入的 collection_name
        2. .env / 环境变量中的 QDRANT_COLLECTION

        如果两者都没有，直接报错。
        绝不允许默认回退到 products_local_hash_1024。
        """
        if collection_name is not None and collection_name.strip():
            return collection_name.strip()

        env_collection_name = os.getenv("QDRANT_COLLECTION")

        if env_collection_name is not None and env_collection_name.strip():
            return env_collection_name.strip()

        raise ValueError(
            "Missing QDRANT_COLLECTION. "
            "Please set QDRANT_COLLECTION in your .env file, "
            "or pass collection_name explicitly when initializing QdrantTool. "
            "Silent fallback to the old LocalHash collection is not allowed."
        )

    def _create_client(self) -> QdrantClient:
        if self.qdrant_mode == "local":
            return QdrantClient(path=self.qdrant_path)

        if self.qdrant_mode == "memory":
            return QdrantClient(":memory:")

        if self.qdrant_mode == "server":
            return QdrantClient(host=self.host, port=self.port)

        raise ValueError(
            f"Unsupported QDRANT_MODE: {self.qdrant_mode}. "
            "Supported modes: local, memory, server."
        )

    def close(self) -> None:
        """
        主动关闭 Qdrant client，避免 Windows 下解释器退出时触发 portalocker/msvcrt 析构异常。
        """
        try:
            self.client.close()
        except Exception:
            pass

    def collection_exists(self) -> bool:
        try:
            return self.client.collection_exists(
                collection_name=self.collection_name
            )
        except Exception:
            try:
                self.client.get_collection(
                    collection_name=self.collection_name
                )
                return True
            except Exception:
                return False

    def create_collection(self, recreate: bool = False) -> None:
        exists = self.collection_exists()

        if exists and recreate:
            self.client.delete_collection(
                collection_name=self.collection_name
            )
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                ),
            )

    def upsert_points(
        self,
        ids: Sequence[PointId],
        vectors: Sequence[List[float]],
        payloads: Sequence[Dict[str, Any]],
    ) -> None:
        if not (len(ids) == len(vectors) == len(payloads)):
            raise ValueError(
                "ids, vectors and payloads must have the same length."
            )

        points = []

        for point_id, vector, payload in zip(ids, vectors, payloads):
            if len(vector) != self.vector_size:
                raise ValueError(
                    f"Vector dimension mismatch for point {point_id}. "
                    f"Expected {self.vector_size}, got {len(vector)}."
                )

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload,
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )

    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        if len(query_vector) != self.vector_size:
            raise ValueError(
                f"Query vector dimension mismatch. "
                f"Expected {self.vector_size}, got {len(query_vector)}."
            )

        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )

            points = response.points

        except AttributeError:
            points = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )

        results = []

        for point in points:
            results.append(
                {
                    "id": point.id,
                    "score": point.score,
                    "payload": point.payload or {},
                }
            )

        return results

    def count(self) -> int:
        result = self.client.count(
            collection_name=self.collection_name,
            exact=True,
        )
        return int(result.count)

    def get_collection_info(self) -> Dict[str, Any]:
        info = self.client.get_collection(
            collection_name=self.collection_name
        )

        return {
            "collection_name": self.collection_name,
            "vector_size": self.vector_size,
            "qdrant_mode": self.qdrant_mode,
            "qdrant_path": self.qdrant_path,
            "points_count": getattr(info, "points_count", None),
            "status": str(getattr(info, "status", None)),
        }

    def __del__(self):
        """
        防止 Windows shutdown 时 Qdrant 自动析构报错。
        """
        try:
            self.close()
        except Exception:
            pass
