import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

from tools.embedding_provider import get_embedding_provider
from agents.retrieval_agent.retrieval_agent import RetrievalAgent
from agents.ranking_agent.ranking_agent import RankingAgent
from agents.critic_agent.critic_agent import CriticAgent
from agents.guide_agent.guide_agent import GuideAgent


EXPECTED_PROVIDER = "dashscope"
EXPECTED_MODEL = "text-embedding-v4"
EXPECTED_DIM = 1024
EXPECTED_COLLECTION = "products_dashscope_v4_1024_10k"
EXPECTED_MIN_POINTS = 9000

TEST_QUERIES = [
    "waterproof bluetooth shower speaker",
    "lawn mower tire replacement",
    "running shoes women lightweight",
]


def print_section(title: str) -> None:
    print("\n" + "=" * 120)
    print(title)
    print("=" * 120)


def print_subsection(title: str) -> None:
    print("\n" + "-" * 100)
    print(title)
    print("-" * 100)


def get_env(name: str) -> Optional[str]:
    value = os.getenv(name)
    if value is None:
        return None

    value = value.strip()
    if value == "":
        return None

    return value


def assert_equal(name: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise AssertionError(
            f"{name} mismatch: actual={actual!r}, expected={expected!r}"
        )

    print(f"[PASS] {name} = {actual!r}")


def assert_at_least(name: str, actual: int, expected_min: int) -> None:
    if actual < expected_min:
        raise AssertionError(
            f"{name} too small: actual={actual}, expected_min={expected_min}"
        )

    print(f"[PASS] {name} = {actual}, expected_min = {expected_min}")


def embed_query(provider: Any, query: str) -> List[float]:
    """
    兼容当前项目里的 embedding provider 接口。

    当前 DashScopeEmbeddingProvider 使用：
    embed_text(text, text_type="query")
    """
    if hasattr(provider, "embed_text"):
        try:
            return provider.embed_text(query, text_type="query")
        except TypeError:
            return provider.embed_text(query)

    if hasattr(provider, "embed_query"):
        return provider.embed_query(query)

    if hasattr(provider, "embed"):
        return provider.embed(query)

    raise AttributeError(
        f"Unknown embedding provider interface: {provider.__class__.__name__}"
    )


def extract_payload(item: Dict[str, Any]) -> Dict[str, Any]:
    payload = item.get("payload")
    if isinstance(payload, dict):
        return payload

    return item


def extract_title(item: Dict[str, Any]) -> str:
    payload = extract_payload(item)

    for key in [
        "product_title",
        "title",
        "product_name",
        "name",
    ]:
        value = item.get(key)
        if value:
            return str(value)

        value = payload.get(key)
        if value:
            return str(value)

    return "<no title>"


def extract_product_id(item: Dict[str, Any]) -> str:
    payload = extract_payload(item)

    for key in [
        "product_id",
        "id",
        "asin",
    ]:
        value = item.get(key)
        if value:
            return str(value)

        value = payload.get(key)
        if value:
            return str(value)

    return "<no product_id>"


def extract_ranking_result(ranking_output: Any) -> List[Dict[str, Any]]:
    if isinstance(ranking_output, dict):
        ranking_result = ranking_output.get("ranking_result", [])
        if isinstance(ranking_result, list):
            return ranking_result
        return []

    if isinstance(ranking_output, list):
        return ranking_output

    return []


def print_retrieval_top5(results: List[Dict[str, Any]]) -> None:
    print_subsection("Retrieval Top5")

    if not results:
        print("[WARN] Retrieval 没有返回结果")
        return

    for idx, item in enumerate(results[:5], start=1):
        title = extract_title(item)
        product_id = extract_product_id(item)
        score = item.get("score")
        print(f"{idx}. score={score} | product_id={product_id} | title={title}")


def print_ranking_top5(ranking_result: List[Dict[str, Any]]) -> None:
    print_subsection("Ranking Top5")

    if not ranking_result:
        print("[WARN] Ranking 没有返回结果")
        return

    for idx, item in enumerate(ranking_result[:5], start=1):
        title = extract_title(item)
        product_id = extract_product_id(item)
        vector_score = item.get("vector_score")
        final_score = item.get("final_score")
        print(
            f"{idx}. final_score={final_score} | vector_score={vector_score} "
            f"| product_id={product_id} | title={title}"
        )


def is_critic_warn_review(review: Dict[str, Any]) -> bool:
    """
    严格判断 Critic warn 商品。

    本阶段约束：
    - 只有 Critic review 中 status == "warn" 的商品才进入 Critic Warn 商品列表。
    - 不再把 risk / block / reject / fail / warnings / issues 等字段推断为“被拦截”。
    - 避免测试脚本把 Ranking 结果或非 warn 结果误叫成“拦截商品”。
    """
    status = review.get("status")
    if status is None:
        return False

    return str(status).strip().lower() == "warn"


def print_critic_warn_products(critique: Dict[str, Any]) -> List[Dict[str, Any]]:
    print_subsection("Critic Warn 商品")

    reviews = critique.get("reviews", [])
    if not isinstance(reviews, list):
        print("[WARN] critique.reviews 不是 list，无法逐条解析")
        print(f"overall_status = {critique.get('overall_status')}")
        print(f"pass_count = {critique.get('pass_count')}")
        print(f"warn_count = {critique.get('warn_count')}")
        print(f"need_clarification = {critique.get('need_clarification')}")
        return []

    warn_reviews = [
        review
        for review in reviews
        if isinstance(review, dict) and is_critic_warn_review(review)
    ]

    print(f"overall_status = {critique.get('overall_status')}")
    print(f"pass_count = {critique.get('pass_count')}")
    print(f"warn_count = {critique.get('warn_count')}")
    print(f"computed_warn_review_count = {len(warn_reviews)}")
    print(f"need_clarification = {critique.get('need_clarification')}")

    if not warn_reviews:
        print("无 status='warn' 的 Critic review")
        return warn_reviews

    for idx, review in enumerate(warn_reviews, start=1):
        product = review.get("product")
        if isinstance(product, dict):
            title = extract_title(product)
            product_id = extract_product_id(product)
        else:
            title = extract_title(review)
            product_id = extract_product_id(review)

        reason = (
            review.get("reason")
            or review.get("message")
            or review.get("comment")
            or review.get("issues")
            or review.get("warnings")
            or ""
        )

        print(
            f"{idx}. status=warn | product_id={product_id} "
            f"| title={title} | reason={reason}"
        )

    return warn_reviews


def normalize_product_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value

    if isinstance(value, dict):
        for key in [
            "items",
            "products",
            "recommendations",
            "recommended_products",
            "final_recommendations",
        ]:
            nested_value = value.get(key)
            if isinstance(nested_value, list):
                return nested_value

    return []


def extract_guide_recommendations(guide_result: Dict[str, Any]) -> List[Any]:
    """
    从 Guide 结果中提取结构化推荐列表。

    注意：
    - 这里只读取 Guide 自己返回的字段。
    - 不再从 ranking_result[:3] 推断 Guide 最终 Top3。
    """
    candidate_keys = [
        "recommendations",
        "recommended_products",
        "final_recommendations",
        "guide_recommendations",
        "top_recommendations",
        "top_products",
        "selected_products",
        "products",
        "items",
    ]

    for key in candidate_keys:
        value = guide_result.get(key)
        products = normalize_product_list(value)
        if products:
            return products

    return []


def print_guide_summary(guide_result: Dict[str, Any]) -> None:
    print_subsection("Guide 推荐与风险摘要")

    recommended_count = guide_result.get("recommended_count")
    risky_count = guide_result.get("risky_count")
    critic_status = guide_result.get("critic_status")

    print(f"Guide 推荐数量 recommended_count = {recommended_count}")
    print(f"Guide 风险商品数量 risky_count = {risky_count}")
    print(f"critic_status = {critic_status}")

    guide_recommendations = extract_guide_recommendations(guide_result)

    print_subsection("Guide 最终 Top3")

    if guide_recommendations:
        print("[Source] Guide structured result")
        for idx, item in enumerate(guide_recommendations[:3], start=1):
            if isinstance(item, dict):
                title = extract_title(item)
                product_id = extract_product_id(item)
                final_score = item.get("final_score")
                print(
                    f"{idx}. final_score={final_score} "
                    f"| product_id={product_id} | title={title}"
                )
            else:
                print(f"{idx}. {item}")
    else:
        print("[INFO] Guide 未返回结构化 Top3，不从 Ranking 结果推断。")
        print("[INFO] 请以 Guide final_answer 内容作为最终推荐展示依据。")

    final_answer = guide_result.get("final_answer")
    if final_answer:
        print("\n[Guide final_answer preview]")
        lines = str(final_answer).splitlines()
        for line in lines[:30]:
            print(line)
        if len(lines) > 30:
            print("... final_answer preview truncated ...")
    else:
        print("\n[WARN] Guide 未返回 final_answer")


def main() -> None:
    print_section("DashScope Main Pipeline Verification")

    project_root = Path.cwd()
    env_path = project_root / ".env"

    print(f"[Project] cwd = {project_root}")
    print(f"[Env] .env exists = {env_path.exists()}")

    load_dotenv(dotenv_path=env_path, override=True)

    embedding_provider_env = get_env("EMBEDDING_PROVIDER")
    embedding_model_env = get_env("EMBEDDING_MODEL")
    embedding_dim_env = int(get_env("EMBEDDING_DIM") or "0")
    qdrant_collection_env = get_env("QDRANT_COLLECTION")
    qdrant_path_env = get_env("QDRANT_PATH")
    qdrant_url_env = get_env("QDRANT_URL")

    print_subsection("环境变量检查")
    print(f"EMBEDDING_PROVIDER = {embedding_provider_env}")
    print(f"EMBEDDING_MODEL = {embedding_model_env}")
    print(f"EMBEDDING_DIM = {embedding_dim_env}")
    print(f"QDRANT_COLLECTION = {qdrant_collection_env}")
    print(f"QDRANT_PATH = {qdrant_path_env}")
    print(f"QDRANT_URL = {qdrant_url_env}")

    assert_equal("EMBEDDING_PROVIDER", embedding_provider_env, EXPECTED_PROVIDER)
    assert_equal("EMBEDDING_MODEL", embedding_model_env, EXPECTED_MODEL)
    assert_equal("EMBEDDING_DIM", embedding_dim_env, EXPECTED_DIM)
    assert_equal("QDRANT_COLLECTION", qdrant_collection_env, EXPECTED_COLLECTION)

    print_subsection("Embedding Provider 检查")
    provider = get_embedding_provider()
    print(f"provider_class = {provider.__class__.__name__}")

    test_vec = embed_query(provider, TEST_QUERIES[0])
    print(f"test_query_vector_dim = {len(test_vec)}")
    assert_equal("query_vector_dim", len(test_vec), EXPECTED_DIM)

    print_subsection("初始化主链路 Agent")
    retrieval_agent = RetrievalAgent()
    ranking_agent = RankingAgent()
    critic_agent = CriticAgent()
    guide_agent = GuideAgent()

    qdrant = retrieval_agent.qdrant

    print(f"RetrievalAgent.provider_class = {retrieval_agent.provider.__class__.__name__}")
    print(f"RetrievalAgent.qdrant.collection_name = {qdrant.collection_name}")
    print(f"RetrievalAgent.qdrant.vector_size = {qdrant.vector_size}")
    print(f"RetrievalAgent.qdrant.qdrant_mode = {qdrant.qdrant_mode}")
    print(f"RetrievalAgent.qdrant.qdrant_path = {qdrant.qdrant_path}")

    assert_equal(
        "RetrievalAgent.qdrant.collection_name",
        qdrant.collection_name,
        EXPECTED_COLLECTION,
    )
    assert_equal("RetrievalAgent.qdrant.vector_size", int(qdrant.vector_size), EXPECTED_DIM)

    point_count = qdrant.count()
    assert_at_least("Qdrant collection point_count", point_count, EXPECTED_MIN_POINTS)

    try:
        for query in TEST_QUERIES:
            print_section(f"QUERY: {query}")

            print_subsection("当前主链路配置")
            print(f"当前 EMBEDDING_PROVIDER = {embedding_provider_env}")
            print(f"当前 EMBEDDING_MODEL = {embedding_model_env}")
            print(f"当前 QDRANT_COLLECTION = {qdrant.collection_name}")
            print(f"Qdrant collection 点数 = {point_count}")

            retrieval_results = retrieval_agent.run(query=query, top_k=15)
            print(f"[Retrieval] candidate_count = {len(retrieval_results)}")
            print_retrieval_top5(retrieval_results)

            ranking_output = ranking_agent.run(
                query=query,
                retrieval_results=retrieval_results,
                top_k=5,
            )
            ranking_result = extract_ranking_result(ranking_output)
            print(f"[Ranking] ranked_count = {len(ranking_result)}")
            print_ranking_top5(ranking_result)

            critique = critic_agent.run(
                query=query,
                ranking_result=ranking_result,
            )
            print_critic_warn_products(critique)

            guide_result = guide_agent.run(
                query=query,
                ranking_result=ranking_result,
                critique=critique,
                top_k=3,
            )
            print_guide_summary(guide_result)

        print_section("Verification Finished")
        print("[PASS] 主链路只读验证脚本运行完成")
        print(f"[PASS] 主链路确认使用 collection = {EXPECTED_COLLECTION}")
        print(f"[PASS] 主链路确认使用 embedding provider = {EXPECTED_PROVIDER}")
        print("[NOTE] 本脚本未重建索引、未做 BM25、未做 NDCG、未修改 AgentCard")

    finally:
        if hasattr(retrieval_agent, "qdrant") and hasattr(retrieval_agent.qdrant, "close"):
            retrieval_agent.qdrant.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        message = str(exc)
        print("\n[FAILED] DashScope main pipeline verification failed")
        print(f"[ErrorType] {exc.__class__.__name__}")
        print(f"[ErrorMessage] {message}")

        if "EOF occurred in violation of protocol" in message or "SSLEOFError" in message:
            print("\n[提示] 如果这是 DashScope API 的 SSL EOF 问题，请先关闭代理、VPN、TUN 模式后重试。")

        raise
