from typing import Dict, Any, List
from a2a_core.artifact import Artifact
from tools.embedding_provider import get_embedding_provider
from tools.qdrant_tool import QdrantTool


class RetrievalAgent:
    """
    Retrieval Agent

    负责：
    1. 读取用户 query / query rewrite
    2. 调用 embedding provider
    3. 查询 Qdrant
    4. 返回 topK 商品候选
    """

    def __init__(self):
        self.name = "retrieval_agent"
        self.provider = get_embedding_provider()
        self.qdrant = QdrantTool()

    def run(
        self,
        query: str,
        intent_data: Dict[str, Any] | None = None,
        top_k: int = 15,
    ) -> List[Dict[str, Any]]:
        intent_data = intent_data or {}

        query_rewrites = intent_data.get("query_rewrites") or [query]

        all_results: List[Dict[str, Any]] = []
        seen_ids = set()

        for q in query_rewrites[:3]:
            query_vector = self.provider.embed_text(q, text_type="query")
            results = self.qdrant.search(query_vector=query_vector, top_k=top_k)

            for item in results:
                product_id = item.get("payload", {}).get("product_id")

                if product_id in seen_ids:
                    continue

                seen_ids.add(product_id)
                item["query_used"] = q
                all_results.append(item)

        all_results.sort(key=lambda x: x.get("score", 0.0), reverse=True)

        return all_results[:top_k]

    def to_artifact(self, task_id: str, data: Dict[str, Any]) -> Artifact:
        return Artifact(
            name="retrieval_result.json",
            task_id=task_id,
            data=data,
            created_by=self.name,
        )
