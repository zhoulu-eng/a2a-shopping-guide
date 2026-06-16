from tools.llm_provider import get_llm_provider


def main() -> None:
    prompt = "请用一句话解释什么是电商搜索召回"

    provider = get_llm_provider()
    answer = provider.generate(prompt)

    print("====== LLM Provider Test ======")
    print(f"provider = {getattr(provider, 'provider_name', provider.__class__.__name__)}")
    print(f"model    = {getattr(provider, 'model', 'unknown')}")
    print("prompt   =")
    print(prompt)
    print("answer   =")
    print(answer)

    if not answer or not answer.strip():
        raise RuntimeError("LLM answer is empty.")

    print("====== Test Passed ======")


if __name__ == "__main__":
    main()
