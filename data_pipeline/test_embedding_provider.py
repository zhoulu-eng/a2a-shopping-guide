from typing import List
import math

from tools.embedding_provider import get_embedding_provider


def vector_norm(vector: List[float]) -> float:
    return math.sqrt(sum(x * x for x in vector))


def main() -> None:
    query = "waterproof bluetooth shower speaker"

    provider = get_embedding_provider()
    vector = provider.embed_text(query, text_type="query")

    print("====== Embedding Provider Test ======")
    print(f"provider = {getattr(provider, 'provider_name', provider.__class__.__name__)}")
    print(f"model    = {getattr(provider, 'model', 'unknown')}")
    print(f"dim      = {len(vector)}")
    print(f"expected = {getattr(provider, 'dimension', 'unknown')}")
    print(f"norm     = {vector_norm(vector):.6f}")
    print("first_10 =")
    print([round(x, 6) for x in vector[:10]])

    expected_dim = getattr(provider, "dimension", None)
    if expected_dim is not None and len(vector) != expected_dim:
        raise RuntimeError(
            f"Embedding dimension mismatch: expected {expected_dim}, got {len(vector)}"
        )

    if not vector:
        raise RuntimeError("Embedding vector is empty.")

    if all(abs(x) < 1e-12 for x in vector):
        raise RuntimeError("Embedding vector is all zeros.")

    print("====== Test Passed ======")


if __name__ == "__main__":
    main()
