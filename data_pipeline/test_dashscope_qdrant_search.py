
"""
Test DashScope query embedding + Qdrant product vector search.

Stage:
? 1 ????? DashScope Embedding ??????????????

Usage:
python -m data_pipeline.test_dashscope_qdrant_search
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, List

from dotenv import load_dotenv
from qdrant_client import QdrantClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_PROVIDER = "dashscope"
EXPECTED_MODEL = "text-embedding-v4"
EXPECTED_DIM = 1024
EXPECTED_COLLECTION = "products_dashscope_v4_1024_10k"

TEST_QUERIES = [
    "waterproof bluetooth shower speaker",
    "lawn mower tire replacement",
    "running shoes women lightweight",
]


def safe_print(message: str = "") -> None:
    print(message, flush=True)


def load_env() -> None:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        raise FileNotFoundError(f".env not found: {env_path}")

    load_dotenv(dotenv_path=env_path, override=True)


def validate_env() -> dict:
    provider = os.getenv("EMBEDDING_PROVIDER")
    model = os.getenv("EMBEDDING_MODEL")
    dim = int(os.getenv("EMBEDDING_DIM", "0"))
    qdrant_mode = os.getenv("QDRANT_MODE", "local")
    qdrant_path = os.getenv("QDRANT_PATH", ".qdrant")
    collection = os.getenv("QDRANT_COLLECTION")

    errors = []

    if provider != EXPECTED_PROVIDER:
        errors.append(f"EMBEDDING_PROVIDER should be {EXPECTED_PROVIDER}, got {provider}")

    if model != EXPECTED_MODEL:
        errors.append(f"EMBEDDING_MODEL should be {EXPECTED_MODEL}, got {model}")

    if dim != EXPECTED_DIM:
        errors.append(f"EMBEDDING_DIM should be {EXPECTED_DIM}, got {dim}")

    if qdrant_mode != "local":
        errors.append(f"QDRANT_MODE should be local, got {qdrant_mode}")

    if collection != EXPECTED_COLLECTION:
        errors.append(f"QDRANT_COLLECTION should be {EXPECTED_COLLECTION}, got {collection}")

    if not os.getenv("DASHSCOPE_API_KEY"):
        errors.append("DASHSCOPE_API_KEY is missing")

    if errors:
        raise RuntimeError("Env validation failed:\n" + "\n".join(f"- {e}" for e in errors))

    return {
        "provider": provider,
        "model": model,
        "dim": dim,
        "qdrant_path": qdrant_path,
        "collection": collection,
    }


def get_embedding_provider() -> Any:
    from tools.embedding_provider import get_embedding_provider as _get_embedding_provider

    return _get_embedding_provider()


def embed_query(provider: Any, query: str) -> List[float]:
    if hasattr(provider, "embed_text"):
        vector = provider.embed_text(query)
    elif hasattr(provider, "embed_query"):
        vector = provider.embed_query(query)
    elif hasattr(provider, "embed_texts"):
        vector = provider.embed_texts([query])[0]
    elif hasattr(provider, "encode"):
        vector = provider.encode([query])[0]
    else:
        raise AttributeError(
            "Embedding provider has no supported query embedding method. "
            "Expected one of: embed_text, embed_query, embed_texts, encode"
        )

    if hasattr(vector, "tolist"):
        vector = vector.tolist()

    return [float(x) for x in vector]


def qdrant_search(
    client: QdrantClient,
    collection_name: str,
    query_vector: List[float],
    limit: int = 5,
) -> list:
    """
    Compatible with different qdrant-client versions.

    Some versions use client.search(...).
    Newer versions prefer client.query_points(...).
    """

    if hasattr(client, "search"):
        return client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            limit=limit,
            with_payload=True,
        )

    if hasattr(client, "query_points"):
        response = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )

        if hasattr(response, "points"):
            return response.points

        return response

    raise AttributeError("QdrantClient has neither search nor query_points method")


def print_result_row(rank: int, point: Any) -> None:
    payload = point.payload or {}

    product_id = payload.get("product_id", "")
    product_title = payload.get("product_title", "")
    brand = payload.get("brand", "")
    color = payload.get("color", "")

    score = getattr(point, "score", None)

    safe_print(f"rank          = {rank}")
    safe_print(f"score         = {score}")
    safe_print(f"product_id    = {product_id}")
    safe_print(f"product_title = {product_title}")
    safe_print(f"brand         = {brand}")
    safe_print(f"color         = {color}")
    safe_print("-" * 80)


def main() -> int:
    client = None

    try:
        safe_print("====== DashScope Qdrant Search Test ======")

        load_env()
        env = validate_env()

        safe_print("[Env] Validation passed")
        safe_print(f"[Env] EMBEDDING_PROVIDER={env['provider']}")
        safe_print(f"[Env] EMBEDDING_MODEL={env['model']}")
        safe_print(f"[Env] EMBEDDING_DIM={env['dim']}")
        safe_print(f"[Env] QDRANT_PATH={env['qdrant_path']}")
        safe_print(f"[Env] QDRANT_COLLECTION={env['collection']}")

        safe_print()
        safe_print("[Embedding] Loading provider")
        provider = get_embedding_provider()
        safe_print(f"[Embedding] Provider class: {provider.__class__.__name__}")

        safe_print()
        safe_print("[Qdrant] Opening local client")
        client = QdrantClient(path=env["qdrant_path"])

        collections = [c.name for c in client.get_collections().collections]
        safe_print(f"[Qdrant] Existing collections: {collections}")

        if env["collection"] not in collections:
            raise RuntimeError(f"Target collection not found: {env['collection']}")

        info = client.get_collection(env["collection"])
        safe_print(f"[Qdrant] Target collection points_count={info.points_count}")
        safe_print(f"[Qdrant] Target collection vectors_config={info.config.params.vectors}")

        if not info.points_count:
            raise RuntimeError(f"Target collection is empty: {env['collection']}")

        for query in TEST_QUERIES:
            safe_print()
            safe_print("=" * 100)
            safe_print(f"QUERY: {query}")
            safe_print("=" * 100)

            query_vector = embed_query(provider, query)

            safe_print(f"query_embedding_dim = {len(query_vector)}")

            if len(query_vector) != env["dim"]:
                raise RuntimeError(
                    f"Query embedding dim mismatch: expected={env['dim']}, actual={len(query_vector)}"
                )

            results = qdrant_search(
                client=client,
                collection_name=env["collection"],
                query_vector=query_vector,
                limit=5,
            )

            if not results:
                safe_print("No results found.")
                continue

            for rank, point in enumerate(results, start=1):
                print_result_row(rank=rank, point=point)

        safe_print()
        safe_print("====== Search Test Finished ======")
        safe_print("RESULT = PASSED")

        return 0

    except Exception as e:
        safe_print()
        safe_print("====== Search Test Failed ======")
        safe_print(f"RESULT = FAILED")
        safe_print(f"error_type = {type(e).__name__}")
        safe_print(f"error_msg  = {e}")
        return 1

    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    sys.exit(main())
