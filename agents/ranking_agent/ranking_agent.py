from typing import Any, Dict, List

from a2a_core.artifact import Artifact
from tools.ranking_tools import rerank_candidates, explain_ranking


class RankingAgent:
    """
    Ranking Agent

    负责：
    1. 接收 Retrieval Agent 返回的候选商品
    2. 基于向量分数、标题匹配、bullet 匹配、描述匹配等特征进行重排
    3. 输出可解释 ranking features
    4. 生成最终 TopK 推荐候选

    重要原则：
    - 不使用 esci_label 作为排序特征
    - esci_label 只能用于离线评估，不能进入线上 ranking
    """

    def __init__(self):
        self.name = "ranking_agent"

    def run(
        self,
        query: str,
        retrieval_results: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        reranked = rerank_candidates(
            query=query,
            candidates=retrieval_results,
            top_k=top_k,
        )

        ranking_features = [
            explain_ranking(item)
            for item in reranked
        ]

        ranking_result = []

        for rank, item in enumerate(reranked, start=1):
            payload = item.get("payload", {})

            ranking_result.append(
                {
                    "rank": rank,
                    "product_id": payload.get("product_id"),
                    "product_title": payload.get("product_title"),
                    "product_brand": payload.get("product_brand"),
                    "product_color": payload.get("product_color"),
                    "product_description": payload.get("product_description"),
                    "product_bullet_point": payload.get("product_bullet_point"),
                    "vector_score": item.get("score"),
                    "final_score": item.get("final_score"),
                    "ranking_features": item.get("ranking_features", {}),
                }
            )

        return {
            "query": query,
            "top_k": top_k,
            "ranking_features": ranking_features,
            "ranking_result": ranking_result,
        }

    def to_ranking_features_artifact(
        self,
        task_id: str,
        data: Dict[str, Any],
    ) -> Artifact:
        return Artifact(
            name="ranking_features.json",
            task_id=task_id,
            data={
                "query": data.get("query"),
                "features": data.get("ranking_features", []),
            },
            created_by=self.name,
        )

    def to_ranking_result_artifact(
        self,
        task_id: str,
        data: Dict[str, Any],
    ) -> Artifact:
        return Artifact(
            name="ranking_result.json",
            task_id=task_id,
            data={
                "query": data.get("query"),
                "top_k": data.get("top_k"),
                "results": data.get("ranking_result", []),
            },
            created_by=self.name,
        )
