from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional
import os

from dotenv import load_dotenv


@dataclass
class LLMConfig:
    provider: str
    model: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    temperature: float = 0.2
    max_tokens: int = 512


class LLMProvider(ABC):
    """
    LLM Provider 抽象基类。

    设计目标：
    1. GuideAgent / CriticAgent 后续不直接依赖具体厂商 SDK
    2. 支持 DeepSeek / OpenAI / Mock 三种来源
    3. 对外只暴露 generate(prompt: str) -> str
    """

    provider_name: str
    model: str

    @abstractmethod
    def generate(self, prompt: str) -> str:
        pass


class MockLLMProvider(LLMProvider):
    """
    无 API Key 兜底 LLM。

    注意：
    它不是真实大模型，不具备推理能力。
    只用于保证工程链路可跑通。
    """

    def __init__(self, model: str = "mock-llm"):
        self.provider_name = "mock"
        self.model = model

    def generate(self, prompt: str) -> str:
        cleaned_prompt = str(prompt).replace("\n", " ").strip()
        preview = cleaned_prompt[:80]

        return (
            "【MockLLM】这是一个兜底回答，用于验证 LLM 接入层链路。"
            f"收到的 prompt 前 80 字符为：{preview}"
        )


class OpenAIChatProvider(LLMProvider):
    """
    OpenAI Chat Provider。

    默认配置：
    - LLM_PROVIDER=openai
    - LLM_MODEL=gpt-4o-mini

    需要：
    - LLM_API_KEY 或 OPENAI_API_KEY
    - LLM_BASE_URL 可选
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ):
        self.provider_name = "openai"
        self.model = model
        self.api_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL")
        self.temperature = temperature
        self.max_tokens = max_tokens

        if not self.api_key:
            raise RuntimeError(
                "LLM API key is missing for OpenAI. "
                "Please set LLM_API_KEY or OPENAI_API_KEY in your .env file, "
                "or switch LLM_PROVIDER=mock."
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

    def generate(self, prompt: str) -> str:
        cleaned_prompt = str(prompt).strip()

        if not cleaned_prompt:
            raise ValueError("LLM prompt is empty.")

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "你是一个严谨、简洁的电商搜索推荐系统助手。",
                    },
                    {
                        "role": "user",
                        "content": cleaned_prompt,
                    },
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        except Exception as exc:
            raise RuntimeError(
                "OpenAI chat request failed. "
                f"provider=openai, model={self.model}, error={repr(exc)}"
            ) from exc

        content = response.choices[0].message.content

        if not content:
            raise RuntimeError("OpenAI chat response is empty.")

        return content.strip()


class DeepSeekChatProvider(LLMProvider):
    """
    DeepSeek Chat Provider。

    默认配置：
    - LLM_PROVIDER=deepseek
    - LLM_MODEL=deepseek-v4-flash
    - LLM_BASE_URL=https://api.deepseek.com

    说明：
    DeepSeek 支持 OpenAI Chat Completions 格式，因此这里复用 openai Python SDK。
    """

    def __init__(
        self,
        model: str = "deepseek-v4-flash",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ):
        self.provider_name = "deepseek"
        self.model = model
        self.api_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        self.base_url = base_url or os.getenv("LLM_BASE_URL") or "https://api.deepseek.com"
        self.temperature = temperature
        self.max_tokens = max_tokens

        if not self.api_key:
            raise RuntimeError(
                "LLM API key is missing for DeepSeek. "
                "Please set LLM_API_KEY or DEEPSEEK_API_KEY in your .env file, "
                "or switch LLM_PROVIDER=mock."
            )

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "openai package is not installed. "
                "Please run: python -m pip install openai"
            ) from exc

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
        )

    def generate(self, prompt: str) -> str:
        cleaned_prompt = str(prompt).strip()

        if not cleaned_prompt:
            raise ValueError("LLM prompt is empty.")

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "你是一个严谨、简洁的电商搜索推荐系统助手。",
                    },
                    {
                        "role": "user",
                        "content": cleaned_prompt,
                    },
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=False,
            )
        except Exception as exc:
            raise RuntimeError(
                "DeepSeek chat request failed. "
                f"provider=deepseek, model={self.model}, "
                f"base_url={self.base_url}, error={repr(exc)}"
            ) from exc

        content = response.choices[0].message.content

        if not content:
            raise RuntimeError("DeepSeek chat response is empty.")

        return content.strip()


def _get_float_env(name: str, default: float) -> float:
    raw_value = os.getenv(name)

    if raw_value is None or raw_value.strip() == "":
        return default

    try:
        return float(raw_value)
    except ValueError as exc:
        raise ValueError(f"Invalid {name}={raw_value}. It must be a float.") from exc


def _get_int_env(name: str, default: int) -> int:
    raw_value = os.getenv(name)

    if raw_value is None or raw_value.strip() == "":
        return default

    try:
        return int(raw_value)
    except ValueError as exc:
        raise ValueError(f"Invalid {name}={raw_value}. It must be an integer.") from exc


def get_llm_provider() -> LLMProvider:
    """
    从 .env 读取配置，返回对应的 LLM Provider。

    支持：
    - LLM_PROVIDER=mock
    - LLM_PROVIDER=openai
    - LLM_PROVIDER=deepseek

    相关配置：
    - LLM_MODEL
    - LLM_API_KEY
    - LLM_BASE_URL
    - LLM_TEMPERATURE
    - LLM_MAX_TOKENS
    """

    load_dotenv()

    provider = os.getenv("LLM_PROVIDER", "mock").strip().lower()
    temperature = _get_float_env("LLM_TEMPERATURE", 0.2)
    max_tokens = _get_int_env("LLM_MAX_TOKENS", 512)

    if provider == "mock":
        model = os.getenv("LLM_MODEL", "mock-llm").strip()
        return MockLLMProvider(model=model)

    if provider == "openai":
        model = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
        return OpenAIChatProvider(
            model=model,
            api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL"),
            temperature=temperature,
            max_tokens=max_tokens,
        )

    if provider == "deepseek":
        model = os.getenv("LLM_MODEL", "deepseek-v4-flash").strip()
        return DeepSeekChatProvider(
            model=model,
            api_key=os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL") or "https://api.deepseek.com",
            temperature=temperature,
            max_tokens=max_tokens,
        )

    raise NotImplementedError(
        f"Unsupported LLM provider: {provider}. "
        "Supported providers: mock, openai, deepseek."
    )
